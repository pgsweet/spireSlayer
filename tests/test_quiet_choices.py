"""Quiet-turn context is derived only from confirmed choices and play order."""

from copy import deepcopy
from unittest import TestCase

from live.ppo_probe import _combat
from src.training import decision_stats as stats
from tests.test_room_choices import action
from tests.test_turn_evidence import DEFEND, STRIKE, labels


def hand(*others, turn=1, floor=3):
    frame = _combat("Buff", False)
    obs = frame["observation"]
    obs["visible"]["floor"] = floor
    combat = obs["combat"]
    combat["turn"] = turn
    cards = combat["piles"][0]["cards"]
    cards[0]["card_type"] = "Attack"
    cards[1]["card_type"] = "Skill"
    if "Attack" not in others:
        # The unaffordable Strike remains visible in hand.
        frame["legal_actions"][:] = [a for a in frame["legal_actions"] if a["action_id"] != STRIKE]
        combat["playable_targets"][0] = None
    for i, kind in enumerate(others, 2):
        if kind == "Attack":
            continue
        name = "DEFEND_IRONCLAD" if kind == "Defend" else kind.upper()
        cards.append(dict(cards[1], net_id=i, instance_id=str(i), model_id=name,
                          card_type="Skill" if kind == "Defend" else kind))
        combat["playable_targets"].append([])
        frame["legal_actions"].append(action(str(i), "play_card", card_id=i, instance_id=str(i), target_id=None))
    return frame


def count(*choices):
    return stats.count([(frame, key, 0) for frame, key in choices], [labels(0, .2)] * len(choices))


class QuietChoices(TestCase):
    def test_only_defend_uses_legal_cards_even_with_duplicate_defends_potions_and_end_turn(self):
        frame = hand("Defend")
        frame["legal_actions"].append(action("use", "use_potion", slot=0, target_id=1))
        before = deepcopy(frame)
        r = count((frame, "2"), (frame, "end_turn"), (frame, "use"))
        self.assertEqual(frame, before)
        self.assertEqual((r["quiet"], r["quiet_defend"], r["quiet_only"], r["quiet_only_defend"]), (3, 1, 3, 1))
        self.assertEqual((r["quiet_attack"], r["quiet_skill"], r["quiet_alone"]), (0, 0, 1))

    def test_options_overlap_but_each_type_counts_once_and_missing_type_is_an_alternative(self):
        frame = hand("Attack", "Skill", "Skill", "Power", "Other")
        frame["observation"]["combat"]["creatures"][1]["hp"] = 6
        r = count((frame, DEFEND), (frame, STRIKE))
        self.assertEqual(r["quiet_only"], 0)
        for key in ("attack", "skill", "power", "unknown", "finish"):
            self.assertEqual((r["quiet_" + key], r["quiet_" + key + "_defend"]), (2, 1))
        missing = hand("Skill")
        del missing["observation"]["combat"]["piles"][0]["cards"][-1]["card_type"]
        r = count((missing, DEFEND))
        self.assertEqual((r["quiet_only"], r["quiet_unknown_defend"], r["quiet_attack"]), (0, 1, 0))

    def test_hint_requires_player_power_and_all_living_enemies_quiet(self):
        frame = hand()
        player, enemy = frame["observation"]["combat"]["creatures"]
        for name in ("BARRICADE_POWER", "JUGGERNAUT_POWER"):
            player["powers"] = [dict(model_id=name, amount=1)]
            self.assertEqual(count((frame, DEFEND))["quiet_synergy_defend"], 1)
        player["powers"], enemy["powers"] = [], player["powers"]
        self.assertEqual(count((frame, DEFEND))["quiet_synergy"], 0)
        enemy["next_move"]["intents"] = []
        self.assertEqual(count((frame, DEFEND)), count())

    def test_order_tracks_cards_across_prompts_but_never_turns_or_fights(self):
        f = hand("Attack")
        nested = dict(observation=dict(combat={}, decision=dict(kind="card_choice")), legal_actions=[])
        potion = hand()
        potion["legal_actions"].append(action("use", "use_potion", slot=0, target_id=1))
        r = count((potion, "use"), (f, DEFEND), (nested, "choose"), (f, DEFEND),
                  (hand(), DEFEND), (hand(turn=2), DEFEND), (hand(turn=2, floor=4), DEFEND))
        self.assertEqual([r["quiet_" + k] for k in ("alone", "first", "middle", "last")], [2, 1, 1, 1])
        self.assertEqual(r["quiet_only_after"], 1)
        attack = _combat("Attack", False)
        attack["observation"]["combat"]["turn"] = 1
        attack["observation"]["visible"]["floor"] = 3
        r = count((attack, STRIKE), (hand(), DEFEND), (hand(), "end_turn"), (hand(), DEFEND))
        self.assertEqual((r["quiet_last"], r["quiet_alone"], r["quiet_only_after"]), (1, 1, 1))

    def test_legacy_rows_load_and_inconsistent_context_is_rejected(self):
        r = count((hand(), DEFEND))
        old = {k:v for k,v in r.items() if k in stats._DETAILED}
        stats.validate(old, 1)
        self.assertNotIn("quiet_only", old)
        with self.assertRaises(ValueError):
            stats.combine([old, r])
        for changes in (dict(quiet_only=True), dict(quiet_only=0), dict(quiet_only_after=1),
                        dict(quiet_last=1), dict(quiet_attack=1), dict(quiet_synergy_defend=1),
                        dict(quiet_finish=1), dict(quiet_only=0, quiet_only_defend=0)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                stats.validate(r | changes, 1)
        del r["quiet_power"]
        with self.assertRaises(ValueError):
            stats.validate(r, 1)
