"""No simulator or checkpoint files required for the frozen panel checks."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_worker as worker, ppo_checkpoint
from tests import analyze_learning as learning, analyze_survival as survival
from tests.check_linked_build import RETURNING_HOSTS


def campaign(*rooms, hp=55, deck=3):
    """Last room per act for one campaign ending in death."""
    acts = [dict(cleared=i < len(rooms) - 1, route=[dict(point_type=room)], boss=f"B{i+1}")
            for i, room in enumerate(rooms)]
    snapshots = [dict(hp=hp, cards=["A"] * deck, damage_bp=None) for room in rooms if room == "Boss"]
    return dict(acts=acts, outcome="death", metrics=dict(bosses=snapshots))


class SurvivalTests(TestCase):
    def test_room_deaths_use_all_visits_including_repeated_rooms(self):
        first = campaign("Boss", "Boss", "Elite")
        first["acts"][2]["route"][:0] = [dict(point_type="Monster"), dict(point_type="Elite")]
        second = campaign("Boss", "Boss", "Monster")
        result = survival.summary([first, second])["acts"][2]
        self.assertEqual(result["room_visits"], {"Monster": 2, "Elite": 2})
        self.assertEqual(result["deaths"], {"Monster": 1, "Elite": 1})

    def test_entry_is_measured_only_at_boss_and_room_counts_are_conditional(self):
        before = campaign("Boss", "Elite")
        lost = campaign("Boss", "Boss")
        lost["metrics"]["bosses"][1]["damage_bp"] = 2580
        missing = campaign("Boss", "Boss")
        del missing["metrics"]
        final = campaign("Boss", "Boss", "Boss", hp=75, deck=5)
        final["outcome"] = "victory"
        final["acts"][-1]["cleared"] = True
        final["metrics"]["bosses"][1]["damage_bp"] = 10000
        result = survival.summary([before, lost, missing, final])
        second, third = result["acts"][1:]
        self.assertEqual((second["entered"], second["reached_boss"], second["cleared"]), (4, 3, 1))
        self.assertEqual(second["deaths"], {"Elite": 1, "Boss": 2})
        self.assertEqual(second["bosses"], {"B2": {"attempts": 3, "wins": 1,
                                                    "loss_damage_pct": 25.8, "loss_samples": 1}})
        self.assertEqual(second["boss_conversion"], 1 / 3)
        self.assertEqual(second["boss_entry"], dict(samples=2, hp=65, deck=4))
        self.assertEqual(third["boss_entry"], dict(samples=1, hp=75, deck=5))
        self.assertEqual(third["boss_conversion"], 1)
        self.assertIsNone(third["bosses"]["B3"]["loss_damage_pct"])
        self.assertEqual(result["victories"], 1)
        absent = survival.summary([before])["acts"][-1]
        self.assertIsNone(absent["boss_conversion"])
        self.assertEqual(absent["boss_entry"], dict(samples=0, hp=None, deck=None))

    def test_schedule_checks_replacements_and_rejects_swapped_slots(self):
        def batch(retry):
            return [list(pair) for pair in ppo_checkpoint.schedule(400, 1, retry, history=[], action=True, mixed=True)]

        cases = batch(0)
        cases[2] = batch(1)[2]
        record = dict(update=1, cases=cases, replacements=1)
        self.assertEqual(survival.training_pairs(400, [record]), set(map(tuple, cases)))
        with self.assertRaisesRegex(ValueError, "replacements"):
            survival.training_pairs(400, [dict(record, replacements=0)])
        cases[0], cases[1] = cases[1], cases[0]
        with self.assertRaisesRegex(ValueError, "schedule"):
            survival.training_pairs(400, [record])

    def test_draw_overlap_does_not_imply_same_seed(self):
        pairs = {1: {"rate": {("A", 5), ("B", 6)}}, 2: {"rate": {("C", 5), ("B", 6)}}}
        self.assertEqual(survival.overlap(pairs), [
            dict(runs=[1, 2], mode="rate", slots=[2, 2], shared_draws=2, shared_pairs=1)])

    def test_plan_catches_shared_primary_and_reserve_draws_before_training(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            survival.check_schedules([1976002, 1976003], updates=2)
        # A shift of one full batch puts new primary draws on the old first reserve.
        with self.assertRaisesRegex(ValueError, "overlap"):
            survival.check_schedules([1976002, 1976042], updates=2)
        with self.assertRaisesRegex(ValueError, "distinct"):
            survival.check_schedules([1976002, 1976002], updates=2)
        report = survival.check_schedules([1976002, 2016002, 2056002])
        self.assertEqual(report["draws_per_run"], 32000)
        self.assertEqual(report["runs"], [1976002, 2016002, 2056002])

    def test_common_maps_across_repetitions_keep_areas_distinct_and_source_once(self):
        a = campaign("Boss", "Elite")
        b = campaign("Boss", "Boss", "Monster")
        invalid = dict(outcome="invalid", reason="native_error")
        panel = {(area, seed): a for area in worker.MIXED_AREAS for seed in ("x", "y")}
        models = {(run, mode): panel for run in (1, 2) for mode in ("source", "control", "rate")}
        models[1, "rate"] = {**panel, ("overgrowth", "x"): invalid, ("underdocks", "x"): b}
        models[2, "control"] = {**panel, ("overgrowth", "y"): invalid}
        with self.assertRaisesRegex(ValueError, "comparable"):
            survival.compare(models)
        models[2, "control"] = {**panel, ("underdocks", "y"): invalid}
        report = survival.compare(models)
        self.assertEqual(report["area_seed_pairs"], 2)
        self.assertEqual(report["unique_seed_names"], 2)
        self.assertEqual([row["mode"] for row in report["invalid"]], ["rate", "control"])
        self.assertEqual(len(report["policies"]), 5)
        self.assertEqual([r["valid"] for r in report["policies"]], [2] * 5)
        self.assertEqual([r["acts"][-1]["entered"] for r in report["policies"]], [0, 0, 1, 0, 0])
        models[2, "source"] = {**panel, ("underdocks", "x"): b}
        with self.assertRaisesRegex(ValueError, "source"):
            survival.compare(models)

    def test_repeated_training_run_and_different_sources_rejected(self):
        first = dict(run=1, source="a", backend="cuda", updates=100)
        for second in (first, dict(first, run=2, source="b"), dict(first, run=2, updates=50),
                       dict(first, run=2, backend="numpy")):
            with self.subTest(second=second), patch.object(learning, "learners", side_effect=[
                    (i, {}, {}) for i in (first, second)]), self.assertRaises(ValueError):
                survival.analyze([Path("first"), Path("second")])

    def test_different_starts_and_truncated_training_evidence_rejected(self):
        with TemporaryDirectory() as tmp, patch.object(learning, "_load") as load:
            folder = Path(tmp)
            info = dict(run=1, source="a", backend="cuda", updates=2)
            first = dict(update=1, cases=[["seed", 0]] * ppo_checkpoint.GAMES)
            last = dict(first, update=2, checkpoint="final")

            def save(mode, header, *rows):
                sub = folder / mode
                sub.mkdir(exist_ok=True)
                (sub / "results.jsonl").write_text(
                    "\n".join(map(json.dumps, (dict(header, mode=mode), *rows))))

            save("control", info, first, last)
            save("rate", info, first, last)
            _, actors, _ = learning.learners(folder, rate_only=True)
            self.assertEqual(list(actors), ["source", "control", "rate"])
            load.assert_called_with(folder / "rate", 2, "final")
            for rows in ((info, first), (dict(info, source="b"), first, last),
                         (info, dict(first, cases=first["cases"][:-1]), last),
                         (info, dict(first, cases=[["other", 0]] * ppo_checkpoint.GAMES), last)):
                save("rate", *rows)
                with self.assertRaisesRegex(ValueError, "histories"):
                    learning.learners(folder, rate_only=True)

    def test_panel_rejects_wrong_actor_changed_order_invalid_reason_and_duplicate_seed(self):
        area = "overgrowth"
        actor = b"packed"
        invalid = dict(seed="a", draw=worker.PPO_GROUP_DRAW, outcome="invalid", reason="worker_exchange")
        panel = dict(area=area, host=RETURNING_HOSTS[area], mode="source", actor=sha256(actor).hexdigest(),
                     cases=[invalid, dict(invalid, seed="b")])
        with TemporaryDirectory() as tmp, patch.object(learning.act_policy, "pack", return_value=actor), \
                patch.object(worker, "PPO_GROUP_IDS", [1]), patch.object(worker, "evaluation_panel") as maps:
            folder = Path(tmp)

            def read(data):
                (folder / "overgrowth-source.json").write_text(json.dumps(data))
                return learning.panel_cases(folder, area, "source", object())

            maps.return_value = ["a", "b"]
            self.assertEqual(list(read(panel)), ["a", "b"])
            for changed in (dict(panel, actor="wrong"), dict(panel, cases=panel["cases"][::-1]),
                            dict(panel, cases=[dict(invalid, reason=""), panel["cases"][1]]),
                            dict(panel, cases=panel["cases"][:1])):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    read(changed)
            maps.return_value = ["a", "a"]
            with self.assertRaises(ValueError):
                read(dict(panel, cases=[invalid, invalid]))

    def test_learning_report_preserves_old_counts_and_omits_invalid_maps(self):
        case = dict(campaign("Boss", "Elite"), clears=1)
        invalid = dict(outcome="invalid")
        full = {"a": case, "b": case}
        partial = {"a": case, "b": invalid}
        stream = StringIO()
        with patch.object(learning, "learners", return_value=({}, {"control": 1, "rate": 2}, {})), \
                patch.object(learning, "panel_cases", side_effect=[full, partial] * len(worker.MIXED_AREAS)), \
                redirect_stdout(stream):
            learning.analyze(Path("test"), rate_only=True)
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([(r["valid"], r["common"], r["clears"]) for r in rows],
                         [(2, 1, [1, 0, 0]), (1, 1, [1, 0, 0])] * len(worker.MIXED_AREAS))
