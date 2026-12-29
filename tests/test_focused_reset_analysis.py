"""Matched reset reports preserve area identity, failed trials and within-schedule differences."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_worker as worker
from src.training import act_policy, ppo
from tests import analyze_focused_reset as report
from tests.test_act_speed import campaign_case


def run(seed, room=None, won=False):
    def stage(kind, cleared):
        return dict(route=[dict(point_type=kind)], cleared=cleared, boss="example")

    stages = [stage("Boss", True), stage(room or "Boss", room is None)]
    if room is None:
        stages.append(stage("Boss", won))
    return dict(seed=seed, acts=stages, outcome="victory" if won else "death")


class ResetSummaryTests(TestCase):
    def test_only_the_requested_training_state_is_reset(self):
        state = ppo.initialize(act_policy.V10Policy(5))
        state.step = 45
        for group in (state.first, state.second):
            for m in group:
                m.flat[0] = .4
        state.critic.fill(.3)
        state.turn.fill(.2)
        before = ppo.pack(state)
        arms = report.variants(state)
        self.assertEqual(ppo.pack(arms["intact"]), before)
        self.assertEqual(ppo.pack(arms["warm"]), ppo.pack(ppo.initialize(state.actor)))
        adam = arms["reset_adam"]
        self.assertEqual(adam.step, 0)
        self.assertFalse(any(m.any() for m in adam.first + adam.second))
        self.assertEqual([p.tobytes() for p in adam.parameters()], [p.tobytes() for p in state.parameters()])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            report.check_draws([100, 101], 2)
        self.assertEqual(ppo.pack(state), before)

    def test_area_matched_across_all_arms_and_schedules(self):
        controls = {(area, seed): run(seed, "Elite") for area in worker.MIXED_AREAS for seed in ("a", "b")}
        rows = {"source": controls}
        for schedule in (40, 80):
            for mode in ("intact", "reset_adam", "warm"):
                rows[f"{schedule}-{mode}"] = dict(controls)
        rows["80-warm"]["overgrowth", "a"] = run("a", won=True)
        rows["80-reset_adam"]["overgrowth", "b"] = run("b", "Boss")
        del rows["40-reset_adam"]["underdocks", "a"]
        data = report.compare(rows, [40, 80])
        self.assertEqual(data["unique_seeds"], 2)
        self.assertEqual(data["matched"], 3)
        self.assertEqual(data["arms"]["source"]["underdocks"]["campaigns"], 1)
        self.assertEqual(data["arms"]["source"]["overgrowth"]["pre_boss_deaths"], {"Elite": 2})
        self.assertEqual(data["arms"]["80-reset_adam"]["overgrowth"]["boss_deaths"], 1)
        change = data["mean_change_vs_intact"]["warm"]["all"]
        self.assertEqual((change["wins"], change["act3"], change["pre_boss_deaths"]["Elite"]), (.5, .5, -.5))
        self.assertEqual(data["mean_change_vs_intact"]["warm"]["underdocks"]["wins"], 0)
        self.assertEqual(data, json.loads(json.dumps(data, allow_nan=False)))

    def test_abandonment_keeps_prior_clears_without_creating_a_death(self):
        row = dict(run("a", "Unknown"), outcome="abandoned")
        summary = report.summarize([row])
        self.assertEqual(summary["act2"], 1)
        self.assertEqual(summary["abandoned_act2"], 1)
        self.assertEqual(summary["pre_boss_deaths"], {})
        self.assertEqual(summary["boss_deaths"], 0)

    def test_require_both_complete_panels_and_matching_fingerprint(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        seeds = ("SPIREQ0001", "SPIREQ0002")
        cases = [campaign_case(s, worker.PPO_GROUP_DRAW, 0) for s in seeds]
        cases[1] = dict(seed=seeds[1], draw=worker.PPO_GROUP_DRAW, outcome="invalid", reason="native_error")
        for area, host in report.RETURNING_HOSTS.items():
            path = folder / f"{area}-source.json"
            data = dict(area=area, host=host, mode="source", actor="abc", cases=cases)
            path.write_text(json.dumps(data))
        self.assertEqual(len(report.read_cases(folder, "source", "abc", seeds)), 2)
        for area, host in report.THORNS_HOSTS.items():
            path = folder / f"{area}-source.json"
            path.write_text(json.dumps(dict(data, area=area, host=host)))
        self.assertEqual(len(report.read_cases(folder, "source", "abc", seeds)), 2)
        with self.assertRaisesRegex(ValueError, "Wrong panel hosts"):
            report.read_cases(folder, "source", "abc", seeds, hosts=report.RETURNING_HOSTS)
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Wrong panel hosts"):
            report.read_cases(folder, "source", "abc", seeds)
        for area, host in report.RETURNING_HOSTS.items():
            path = folder / f"{area}-source.json"
            path.write_text(json.dumps(dict(data, area=area, host=host)))
        for change in (dict(actor="xyz"), dict(host="old"), dict(cases=cases[:1]), dict(cases=[cases[0]] * 2)):
            path.write_text(json.dumps(data | change))
            with self.assertRaises(ValueError):
                report.read_cases(folder, "source", "abc", seeds)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            report.read_cases(folder, "source", "abc", seeds)

    def test_checkpoint_and_log_binding(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        arm = folder / "40-intact"
        arm.mkdir()
        state = ppo.initialize(act_policy.V10Policy(41))
        raw = ppo.pack(state)
        digest = sha256(raw).hexdigest()
        (arm / "initial.bin").write_bytes(raw)
        (arm / "2.bin").write_bytes(raw)
        header = dict(mode="intact", run=40, backend="cuda", updates=2, source=digest)
        rows = [dict(update=i, cases=[{}] * report.ppo_checkpoint.GAMES, pairs=[], checkpoint=digest)
                for i in (1, 2)]
        log = arm / "results.jsonl"
        log.write_text("\n".join(map(json.dumps, [header, *rows])))
        with patch.object(report, "panel", return_value=("seed",)):
            with self.assertRaisesRegex(ValueError, "incomplete|Incomplete"):
                report.analyze(folder)
            (arm / "2.bin").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Changed experiment state"):
                report.read_arm(arm, 40, "intact")
            log.write_text("\n".join(map(json.dumps, [header, rows[0]])))
            with self.assertRaisesRegex(ValueError, "log"):
                report.read_arm(arm, 40, "intact")

    def test_complete_report_checks_initialization_before_pooling(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        seed = "SPIREQ0001"
        state = ppo.initialize(act_policy.V10Policy(41))
        state.critic[0, 0] = .5
        digest = sha256(act_policy.pack(state.actor)).hexdigest()
        starts = report.variants(state)
        for mode, initial in starts.items():
            arm = folder / f"40-{mode}"
            arm.mkdir()
            header = dict(mode=mode, run=40, backend="numpy", updates=2, source=sha256(ppo.pack(initial)).hexdigest())
            rows = [dict(update=i, cases=[{}] * report.ppo_checkpoint.GAMES, pairs=[], checkpoint="digest")
                    for i in (1, 2)]
            log = arm / "results.jsonl"
            log.write_text("\n".join(map(json.dumps, [header, *rows])))
        for name in ("source", "40-intact", "40-reset_adam", "40-warm"):
            for area, host in report.RETURNING_HOSTS.items():
                data = dict(area=area, host=host, mode=name, actor=digest,
                            cases=[campaign_case(seed, worker.PPO_GROUP_DRAW, 0)])
                (folder / f"{area}-{name}.json").write_text(json.dumps(data))
        with patch.object(report, "_load", return_value=state), patch.object(report, "panel", return_value=(seed,)):
            result = report.analyze(folder)
            self.assertEqual((result["runs"], result["matched"], result["unique_seeds"]), ([40], 2, 1))
            header["source"] = sha256(ppo.pack(state)).hexdigest()
            log.write_text("\n".join(map(json.dumps, [header, *rows])))
            with self.assertRaisesRegex(ValueError, "initialization"):
                report.analyze(folder)
