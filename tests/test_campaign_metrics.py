"""Observed choices only, no native worker, policy or training data."""

from copy import deepcopy
import json
import unittest

from src.training.campaign_metrics import Metrics, summarize, validate
from tests.test_room_choices import action


def observe(metrics, options, pick=0, *, relics=(), act=0, after=()):
    previous = dict(run=dict(act_index=act), visible=dict(relics=list(relics)),
                    decision=dict(legal_actions=options))
    current = dict(visible=dict(relics=list(after)))
    before = deepcopy((previous, current))
    metrics.observe(previous, options[pick], current)
    if before != (previous, current):
        raise AssertionError("Metrics changed a simulator observation")


def node(kind):
    return action(kind, "choose_map", point_type=kind)


class CampaignMetricsTests(unittest.TestCase):
    def test_only_optional_elite_decisions_are_opportunities(self):
        m = Metrics()
        elite, rest = node("Elite"), node("RestSite")
        observe(m, [elite, rest], 1)
        observe(m, [elite, elite, rest])
        observe(m, [elite, elite])
        observe(m, [elite])
        observe(m, [rest])
        data = m.summary()
        self.assertEqual((data["elite_offered"], data["elite_taken"], data["elite_forced"]), (2, 1, 2))

    def test_take_skip_and_leave_count_each_reward_once(self):
        m = Metrics()
        observe(m, [node("Monster")])
        take = action("take", "choose_room_reward", reward_kind="relic", reward_index=0, model_id="X")
        skip = action("skip", "choose_room_reward", reward_kind="RelicReward", reward_index=0)
        gold = action("gold", "choose_room_reward", reward_kind="gold", reward_index=1)
        leave = action("leave", "leave_room_rewards")
        observe(m, [gold, take, skip, leave])
        observe(m, [take, skip, leave], after=["X"])
        observe(m, [leave])
        observe(m, [take, skip, leave], 1)
        observe(m, [take, skip, leave], 2)
        self.assertEqual(self.reward_counts(m), (3, 1, 2))

    def test_treasure_and_custom_rewards_count_mutually_exclusive_choices_once(self):
        m = Metrics()
        treasure = [action(item, "choose_treasure", model_id=item) for item in ("X", "Y")]
        skip = action("skip", "skip_treasure")
        observe(m, [*treasure, skip], 1, after=["Y"])
        observe(m, [*treasure, skip], 2)
        observe(m, [skip])
        self.assertEqual(self.reward_counts(m), (2, 1, 1))
        choose = "choose_custom_reward"
        linked = [action(kind, choose, reward_index=0, reward_kind=kind) for kind in ("relic", "card")]
        other = action("other", choose, reward_index=1, reward_kind="relic")
        leave = action("leave", "skip_custom_rewards")
        observe(m, [*linked, other, leave], 1)
        observe(m, [other, leave], 1)
        self.assertEqual(self.reward_counts(m), (4, 1, 3))

    def reward_counts(self, m):
        data = m.summary()
        return tuple(data[key] for key in ("relic_offered", "relic_taken", "relic_skipped"))

    def test_shop_counts_legal_offers_once_per_visit_and_purchase_evidence(self):
        m = Metrics()
        shop = node("Shop")
        relic = action("buy", "buy_shop", entry_index=2, entry_kind="relic", model_id="X")
        card = action("card", "buy_shop", entry_index=1, entry_kind="card", model_id="Y")
        leave = action("leave", "leave_shop")
        observe(m, [shop])
        observe(m, [card, relic, leave])
        observe(m, [relic, leave], relics=["X"], after=["X", "X"])
        observe(m, [leave])
        observe(m, [shop], relics=["X", "X"])
        observe(m, [relic, leave], relics=["X", "X"], after=["X", "X"])
        observe(m, [relic, leave], 1)
        data = m.summary()
        self.assertEqual((data["shop_offered"], data["shop_bought"]), (2, 1))
        self.assertEqual(self.reward_counts(m), (0, 0, 0))

    def test_pending_card_prompt_does_not_hide_or_double_count_a_shop_purchase(self):
        m = Metrics()
        observe(m, [node("Shop")])
        buy = action("buy", "buy_shop", entry_index=2, entry_kind="relic", model_id="X")
        pick = action("pick", "choose_cards")
        menu = dict(visible=dict(relics=[]), decision=dict(legal_actions=[buy]))
        prompt = dict(menu, decision=dict(legal_actions=[pick]), outstanding_choice=dict(kind="choose_cards"))
        m.observe(menu, buy, prompt)
        self.assertEqual(m.summary()["shop_bought"], 0)
        sold = dict(entry_index=2, model_id="X", stocked=False)
        m.observe(prompt, pick, dict(menu, shop=dict(entries=[sold])))
        observe(m, [action("leave", "leave_shop")], relics=["X"])
        self.assertEqual((m.summary()["shop_offered"], m.summary()["shop_bought"]), (1, 1))

    def test_later_rows_use_only_trials_that_reached_them(self):
        m = Metrics()
        observe(m, [node("Monster")], relics=["A"])
        early = m.summary()
        observe(m, [node("Elite")], relics=["A", "B"])
        later = m.summary()
        first = dict(point_type="Monster")
        report = summarize([
            dict(metrics=early, acts=[dict(elites=0, cleared=False, route=[first])]),
            dict(metrics=later, acts=[dict(elites=0, cleared=False, route=[first, dict(point_type="Elite")])])])
        self.assertEqual(report["floors"], [
            dict(act=1, row=1, trials=2, mean_relics=1), dict(act=1, row=2, trials=1, mean_relics=2)])
        self.assertEqual(report["elite_wins"], 0)
        self.assertEqual(report["elite_forced"], 1)

    def test_associations_only_include_acts_where_relic_was_seen_before_a_room(self):
        m = Metrics()
        observe(m, [node("Elite")], relics=["A", "A"])
        observe(m, [node("Boss")], relics=["A", "B"])
        observe(m, [node("Monster")], act=1, relics=["A", "C"])
        data = json.loads(json.dumps(m.summary()))
        case = dict(metrics=data, acts=[
            dict(elites=1, cleared=True, route=[dict(point_type="Elite"), dict(point_type="Boss")]),
            dict(elites=0, cleared=False, route=[dict(point_type="Monster")])])
        self.assertIsNone(summarize([{}]))
        report = summarize([{}, case])
        self.assertEqual((report["trials"], report["elite_wins"]), (1, 1))
        self.assertEqual(report["floors"], [
            dict(act=1, row=1, trials=1, mean_relics=2),
            dict(act=1, row=2, trials=1, mean_relics=2),
            dict(act=2, row=1, trials=1, mean_relics=2)])
        self.assertEqual(report["relics"], [
            dict(model_id="A", acts=2, clears=1),
            dict(model_id="B", acts=1, clears=1),
            dict(model_id="C", acts=1, clears=0)])

    def test_malformed_metrics_and_conflicting_route_do_not_publish(self):
        m = Metrics()
        observe(m, [node("Elite"), node("Monster")], relics=["A"])
        data = m.summary()
        self.assertRaises(ValueError, validate, data, [dict(route=[dict(point_type="Monster")])])
        for bad in (dict(extra=0), dict(elite_taken=True), dict(elite_offered=0),
                    dict(relic_taken=-1), dict(shop_bought=1), dict(relic_offered=1),
                    dict(floors=[[True]]), dict(held=[["A", "A"]]), dict(held=[["bad name"]]),
                    dict(floors=[[]]), dict(held=[])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(dict(data, **bad))
