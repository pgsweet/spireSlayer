"""Offline replay of the two buttons in Trial's repeatable Double Down popup."""

from copy import deepcopy
from unittest import TestCase

from src import act_worker, campaign, ppo_evaluation
from src.training import act_policy, rollout, trial_event
from src.training.act_menus import menu_options
from tests.test_act_policy import visible
from tests.test_act_speed import campaign_case
from tests.test_room_choices import action, menu


def event(popup):
    keys = (("GENERIC_POPUP.confirm", "GENERIC_POPUP.cancel") if popup else
            ("TRIAL.pages.REJECT.options.ACCEPT", "TRIAL.pages.REJECT.options.DOUBLE_DOWN"))
    params = [dict(option_index=i, text_key=key, is_proceed=bool(i and not popup)) for i, key in enumerate(keys)]
    buttons = [action(f"choose_event:{i}:{p['text_key']}", "choose_event", **p) for i, p in enumerate(params)]
    state = dict(model_id="TRIAL", finished=False, options=[dict(p, locked=False, chosen=False) for p in params])
    if popup:
        state["confirmation"] = "ABANDON_RUN_CONFIRMATION"
    frame = visible(menu("event_choice", buttons, event=state))
    frame["observation"]["run"]["act_index"] = 2
    frame["observation"]["visible"].update(current_hp=62, floor=3)
    return frame


def abandonment():
    result = campaign_case("SPIREP002", 10, 0)
    last = result["acts"][0]
    last.update(act=3, ancient="OTHER", steps=300, route=[
        dict(row=1, col=3, point_type="Monster"), dict(row=2, col=3, point_type="Unknown")])
    route = [dict(row=i, col=3, point_type="Boss" if i == 16 else "Monster") for i in range(1, 17)]
    result["acts"] = [dict(last, act=i, ancient=ancient, cleared=True, hp=60, steps=i * 100, route=route)
                      for i, ancient in enumerate(("NEOW", "OTHER"), 1)] + [last]
    result.update(steps=300, outcome="abandoned", abandonment=dict(
        confirmation="ABANDON_RUN_CONFIRMATION", action_id="choose_event:0:GENERIC_POPUP.confirm",
        before_hp=62, native_abandoned=True))
    return campaign.training_case(result)


class TrialTests(TestCase):
    def test_cancel_returns_to_identical_repeatable_native_options(self):
        before = event(False)["observation"]
        popup = event(True)["observation"]
        route = [dict(point_type="Unknown")]

        def follow(source, button, result):
            choice = source["decision"]["legal_actions"][button]
            return trial_event.check_transition(source, choice, result, campaign=True, act_index=2, route=route)

        self.assertIsNone(follow(before, 1, popup))
        self.assertIsNone(follow(popup, 1, before))
        self.assertIsNone(follow(before, 1, popup))
        terminal = dict(terminal=True, abandoned=True, decision=dict(kind="run_terminal", legal_actions=[]))
        self.assertEqual(follow(popup, 0, terminal), abandonment()["abandonment"])
        changed = deepcopy(before)
        changed["visible"]["gold"] -= 1
        for src, idx, dest in ((popup, 1, changed), (popup, 1, terminal), (popup, 0, before),
                               (popup, 0, dict(terminal, abandoned=1)), (before, 0, popup),
                               (before, 1, terminal), (before, 1, before)):
            with self.assertRaises(ValueError):
                follow(src, idx, dest)

    def test_replay_requires_an_acknowledged_confirm_after_double_down(self):
        model = act_policy.policy(41, embeddings=True, shared_menu=True)
        case = abandonment()
        before, popup = event(False), event(True)

        def replay(*choices):
            record = rollout.Recorder()
            for frame, i in choices:
                record.record(frame, frame["legal_actions"][i]["action_id"], 2)
            return rollout.unpack(case, "weights", record.pack(case, "weights"), model)

        self.assertEqual(len(replay((before, 1), (popup, 0))), 2)
        for sequence in (((popup, 0),), ((before, 0), (popup, 0)), ((before, 1), (popup, 1))):
            with self.assertRaisesRegex(ValueError, "Missing Trial confirmation"):
                replay(*sequence)

    def test_both_buttons_use_existing_event_policy_and_cannot_be_hidden(self):
        popup = event(True)
        decision = act_policy.encode_act(popup, campaign=True, act_index=2)
        self.assertEqual([slot for slot in decision.slots if slot], [
            "choose_event:0:GENERIC_POPUP.confirm", "choose_event:1:GENERIC_POPUP.cancel"])
        for i in range(2):
            broken = deepcopy(popup)
            broken["observation"]["event"]["options"].pop(i)
            broken["legal_actions"].pop(i)
            with self.assertRaises(ValueError):
                menu_options(broken, act_index=2)

    def test_noncombat_zero_hp_is_insufficient_to_infer_abandonment(self):
        case = abandonment()
        act_worker.validate_case(case, ppo=True, action=True)
        for field, value in (("confirmation", "OTHER"), ("action_id", "choose_event:1:GENERIC_POPUP.cancel"),
                             ("before_hp", 0), ("before_hp", True), ("native_abandoned", 1)):
            bad = dict(case, abandonment=dict(case["abandonment"], **{field: value}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                act_worker.validate_case(bad, ppo=True, action=True)
        bad = deepcopy(case)
        bad["route"][-1]["point_type"] = "Monster"
        for bad in (bad, dict(case, outcome="death"), dict(case, hp=1),
                    {k: v for k, v in case.items() if k != "abandonment"}):
            with self.assertRaises(ValueError):
                act_worker.validate_case(bad, ppo=True, action=True)
        report = ppo_evaluation._summary([case])
        self.assertEqual((report["valid"], report["invalid"], report["victories"]), (1, 0, 0))
        self.assertEqual(report["acts"][2]["abandoned"], 1)
        self.assertFalse(report["acts"][2]["deaths"])
