"""Same-state evidence, complete rest offers and matched campaign outcomes only."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tests import analyze_prompts as report


def rest(hp=80, *, delta=50, reverse=False):
    first, second = ("choose_rest:HEAL", "choose_rest:SMITH")
    if reverse:
        first, second = second, first
    return dict(delta=delta, kind="rest_choice", slot=0, details=dict(
        hp=hp, maximum=80, chosen=first, alternative=second, clears=0, other_clears=1, act=1))


class PromptAnalysisTests(TestCase):
    def test_rest_comparison_handles_both_orientations_ties_and_other_choices(self):
        rows = [rest(), rest(delta=-70, reverse=True), rest(delta=0), rest(79, delta=-1)]
        extra = rest()
        extra["details"]["alternative"] = "choose_rest:OTHER"
        table = report.breakdown([*rows, extra])
        self.assertEqual(table["other_rest_pairs"], 1)
        full = table["rest"]["full"]
        self.assertEqual((full["pairs"], full["heal_higher"], full["smith_higher"], full["ties"]), (3, 2, 0, 1))
        self.assertEqual(full["mean_smith_minus_heal"], -4)
        self.assertEqual(full["smith_cleared_current_act"], 2)
        self.assertEqual(full["heal_cleared_current_act"], 1)
        self.assertEqual(table["rest"]["injured"]["smith_higher"], 1)
        self.assertIsNone(report.breakdown([])["rest"]["full"]["mean_smith_minus_heal"])

    def test_late_combat_uses_current_act_and_rejects_invalid_pairs(self):
        pair = rest()
        pair["kind"] = "combat_action"
        pair["details"].update(act=3, clears=2, other_clears=3, room="Elite", fight=0, other_fight=1)
        result = report.breakdown([pair])
        combat = result["combat"][3]
        self.assertEqual(result["rooms"][3]["Elite"]["alternative_only_survived"], 1)
        self.assertEqual(combat["alternative_cleared_current_act"], 1)
        self.assertEqual(combat["original_cleared_current_act"], 0)
        for change in (dict(hp=81), dict(clears=1), dict(act=1), dict(other_clears=4),
                       dict(chosen=pair["details"]["alternative"]), dict(fight=-1)):
            with self.assertRaises(ValueError):
                report.breakdown([dict(pair, details=pair["details"] | change)])

    def test_only_dispatched_rest_choices_with_matching_bindings_are_probed(self):
        frame = dict(command_ids=["HEAL", "SMITH"], observation=dict(decision=dict(kind="rest_choice"),
                     rest_site=dict(options=[dict(option_id=k, enabled=True) for k in ("HEAL", "SMITH")]),
                     visible=dict(current_hp=60, max_hp=80)))
        offer = dict(event="offer", request="a", frame=frame)
        dispatch = dict(event="dispatch", request="a", action_id="HEAL")
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "sample.jsonl"
            def read(*rows):
                log.write_text("".join(json.dumps(row) + "\n" for row in rows))
                return report.rest_frames([log])
            self.assertEqual(read(offer, dict(dispatch, request="x"), dispatch, dict(offer, request="b")), [frame])
            with self.assertRaises(ValueError):
                read(offer, dict(dispatch, action_id="bad"))
            bad = dict(frame, command_ids=["SMITH", "HEAL"])
            with self.assertRaises(ValueError):
                read(dict(offer, frame=bad), dispatch)
        old = deepcopy(frame)
        def advise(actor, f):
            p = f["observation"]["visible"]["current_hp"] / 80
            return [dict(action_id="HEAL", probability=p), dict(action_id="SMITH", probability=1-p)]
        with patch.object(report, "advise", side_effect=advise):
            observed = report.sensitivity(None, [frame])
        self.assertEqual(observed, dict(quarter=.25, one_short=.9875, full=1))
        self.assertEqual(frame, old)
