"""Observer audit replay uses synthetic observations, never a running game."""

from copy import deepcopy
from unittest import TestCase

from live.audit import decisions
from tests.test_act_policy import visible
from tests.test_room_choices import rewards


def offer(request):
    frame = visible(rewards())
    obs = frame["observation"]
    obs["run"]["act_index"] = 0
    del frame["legal_actions"], obs["decision"]["legal_actions"]
    frame.update(build_menu=True, command_ids=["gold", "skip", "first", "second", "pass", "leave"])
    return dict(event="offer", request=request, frame=frame)


class AuditTests(TestCase):
    def test_waiting_prompt_preserves_intervention_before_timeout(self):
        waiting = dict(event="waiting_prompt", screen="NCombatPileCardSelectScreen")
        row, = decisions([offer("a"), dict(event="preview", request="a", action_id="second"),
                          dict(event="dispatch", request="a", action_id="second"), waiting,
                          dict(event="pause", reason="Paused by player")])
        self.assertEqual(row["waiting_prompts"], [waiting["screen"]])
        self.assertEqual(row["dispatched_id"], "second")
        self.assertEqual(row["pause"], "Paused by player")

    def test_skip_preview_is_not_a_dispatch_and_card_confirmation_is_separate(self):
        before = offer("a")
        after = offer("b")
        after["frame"]["observation"]["visible"]["deck"].append(dict(model_id="Y", upgrades=0))
        entries = [before, dict(event="preview", request="a", action_id="second"),
                   dict(event="dispatch", request="a", action_id="second"),
                   dict(event="navigation", label="Confirm card reward"),
                   after, dict(event="preview", request="b", action_id="leave"), dict(event="pause")]
        a, b = decisions(entries)
        self.assertEqual(a["offers"], ["Take Gold", "Skip gold", "Take X", "Take Y",
                                       "Skip card", "Leave room rewards"])
        self.assertEqual(a["dispatched"], "Take Y")
        self.assertEqual(a["dispatched_id"], "second")
        self.assertEqual(a["navigation"], ["Confirm card reward"])
        self.assertEqual(a["next_change"]["cards_added"], ["Y"])
        self.assertEqual(b["preview"], "Leave room rewards")
        self.assertIsNone(b["dispatched"])
        self.assertIsNone(b["next_change"])

    def test_session_metadata_and_rejected_offer_survive_until_valid_decision(self):
        session = dict(event="session", run_id=70, generation=472, network=19, version="0.4.0")
        rejected = offer("a")
        rejected["frame"]["command_ids"].pop()
        first, second = decisions([session, rejected, dict(event="pause", reason="Unsupported decision"),
                                   offer("b"), dict(event="preview", request="b", action_id="first")])
        self.assertIn("Incomplete live menu commands", first["error"])
        self.assertEqual(first["pause"], "Unsupported decision")
        self.assertEqual(first["offers"], [])
        self.assertEqual(second["session"]["generation"], 472)
        self.assertEqual(second["preview_id"], "first")
        self.assertIsNone(second["dispatched_id"])
        with self.assertRaises(ValueError):
            list(decisions([rejected, dict(event="preview", request="a", action_id="first")]))
        with self.assertRaises(ValueError):
            list(decisions([session, offer("b"), session]))

    def test_no_credit_across_pause_or_for_stale_or_mismatched_commands(self):
        steps = [offer("a"), dict(event="preview", request="a", action_id="gold"),
                 dict(event="dispatch", request="a", action_id="gold")]
        after = offer("b")
        after["frame"]["observation"]["visible"]["gold"] += 12
        self.assertEqual(list(decisions([*steps, after]))[0]["next_change"]["gold"], 12)
        self.assertIsNone(list(decisions([*steps, dict(event="pause"), after]))[0]["next_change"])
        for change in (dict(request="b"), dict(action_id="skip"), dict(action_id="invalid")):
            bad = deepcopy(steps)
            bad[-1].update(change)
            with self.assertRaises(ValueError):
                list(decisions(bad))
        with self.assertRaises(ValueError):
            list(decisions([*steps, steps[-1]]))
