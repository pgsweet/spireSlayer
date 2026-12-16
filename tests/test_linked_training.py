"""Offline training contract: real mutation and checkpoints, injected battle results."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import linked_training as lt
from src.dashboard import Runs, _read


def fixture(network, seed, draw, points):
    def fight(size, kills):
        return dict(hp=10 if size == kills else 0, outcomes=[
            dict(combat_id=i, outcome="defeated" if i < kills else "alive") for i in range(size)
        ])
    fights = [fight(3, min(3, points))]
    if points >= 3:
        fights.append(fight(1, points - 3))
    return dict(network=network, seed=seed, draw_seed=draw, steps=30, targeted_plays=5,
                first_won=points >= 3, second_won=points == 4 if points >= 3 else None,
                card_taken=None, enemy_points=points, fights=fights, phased=True, replay=False,
                policy_version=lt.VERSION)


def batch(runtime, population, draws, progress, cancelled):
    # Deliberately favor the opposite slots on validation.
    for i, (s, d, n) in enumerate(product(lt.SEEDS, draws, lt.NETWORKS), 1):
        rank = n if draws != lt.HOLDOUT else 24 - n
        progress(i, lt.TOTAL, fixture(n, s, d, 4 if rank >= 22 else rank % 4))
    return {s: "a" * 64 for s in lt.SEEDS}


def weights(model):
    return list(map(lt.workers.pack_policy, model.population))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.job = lt.Training(Runs(self.directory), None, _read)

    def run_job(self, job, count, simulate=batch):
        with patch.object(lt, "BLOCK", count), patch.object(lt.workers, "run_population", simulate):
            generation = job.generation
            self.assertEqual(job.request(generation), generation)
            job.runs.worker.join(5)
            self.assertFalse(job.runs.worker.is_alive())

    def test_only_training_defeats_select_parents_and_mutations_reach_next_generation(self):
        original = weights(self.job)
        observed = []

        def run(runtime, population, draws, progress, cancelled):
            observed.append((weights(self.job), draws))
            return batch(runtime, population, draws, progress, cancelled)

        self.run_job(self.job, 2, run)
        self.assertEqual(self.job.status, "completed")
        self.assertEqual(self.job.state["validated_generation"], 2)
        self.assertEqual([draws for _, draws in observed],
                         [lt.HOLDOUT, lt.training_draws(1), lt.training_draws(2), lt.HOLDOUT])
        self.assertEqual(observed[0][0], original)
        self.assertEqual(observed[1][0], original)
        self.assertCountEqual(observed[2][0][:3], original[-3:])
        self.assertTrue(set(observed[2][0][3:]).isdisjoint(original))
        self.assertEqual(observed[-1][0], weights(self.job))
        self.assertEqual(self.job.state["history"][0]["wins"], 24)
        self.assertEqual(self.job.state["history"][0]["points"], 8 * (3 * 4 + sum(i % 4 for i in range(22))))
        self.assertEqual(len(set(lt.HOLDOUT + [d for n in range(1, lt.LIMIT + 1)
                                               for d in lt.training_draws(n)])), 4 * (1 + lt.LIMIT))

    def test_resume_matches_uninterrupted_and_detects_corruption(self):
        self.run_job(self.job, 2)
        other = self.directory / "other"
        other.mkdir()
        first = lt.Training(Runs(other), None, _read)
        self.run_job(first, 1)
        resumed = lt.Training(Runs(other), None, _read)
        self.assertEqual(resumed.status, "completed")
        self.run_job(resumed, 1)
        self.assertEqual(self.job.path.read_bytes(), resumed.path.read_bytes())
        damaged = bytearray(resumed.path.read_bytes())
        damaged[-8] ^= 1
        resumed.path.write_bytes(damaged)
        with self.assertRaises(ValueError):
            lt.Training(Runs(other), None, _read)

    def test_duplicate_incomplete_divergent_failed_or_cancelled_never_advance(self):
        self.run_job(self.job, 1)
        saved = self.job.path.read_bytes()
        for mode in ("duplicate", "missing", "diverged", "cancel", "bad_points", "shutdown"):
            def run(runtime, population, draws, progress, cancelled):
                def report(i, total, case):
                    if mode == "duplicate":
                        case["network"] = 0
                    if mode == "bad_points":
                        case["enemy_points"] += 1
                    if mode == "cancel":
                        cancelled.set()
                    if mode != "missing" or i < total:
                        progress(i, total, case)
                hashes = batch(runtime, population, draws, report, cancelled)
                if mode == "shutdown":
                    raise RuntimeError("worker shutdown")
                if mode == "diverged":
                    hashes[lt.SEEDS[0]] = "b" * 64
                return hashes

            with self.subTest(mode=mode), patch.object(lt.LOG, "exception"):
                self.run_job(self.job, 1, run)
                self.assertEqual(self.job.status, "cancelled" if mode == "cancel" else "failed")
                self.assertEqual(self.job.generation, 1)
                self.assertEqual(self.job.path.read_bytes(), saved)

    def test_fresh_population_has_new_weights_and_preserves_previous_checkpoint(self):
        self.run_job(self.job, 1)
        previous = self.job.path.read_bytes()
        trained = weights(self.job)
        initial = []

        def capture(*args):
            initial.append(weights(self.job))
            return batch(*args)

        with patch.object(lt.workers, "run_population", capture):
            for run_id in (71, 72):
                old_id = self.job.view()["run_id"]
                with patch.object(lt, "_new_id", return_value=run_id):
                    self.assertEqual(self.job.request(1, run_id=old_id, fresh=True, generations=1), 1)
                self.job.runs.worker.join(5)
                self.assertEqual(self.job.status, "completed")
                self.assertEqual(self.job.generation, 1)
                self.assertEqual(self.job.view()["run_id"], run_id)
                self.assertEqual(initial[-3], [lt.workers.pack_policy(p) for p in lt._initial(run_id)])
                self.assertEqual(initial[-3], initial[-2])
                self.assertTrue(set(initial[-3]).isdisjoint(trained))
                self.assertIsNone(self.job.request(1, run_id=old_id, fresh=True, generations=1))
                archives = list(self.directory.glob("linked-training-*.bin"))
                self.assertIn(previous, [p.read_bytes() for p in archives])
                previous = self.job.path.read_bytes()
                trained = weights(self.job)
        self.assertTrue(set(initial[0]).isdisjoint(initial[3]))
        self.assertEqual(len(archives), 2)

    def test_unsuccessful_fresh_baseline_leaves_active_model_intact(self):
        self.run_job(self.job, 2)
        previous = self.job.path.read_bytes()
        before = self.job.view()
        original = weights(self.job)

        def cancel(runtime, population, draws, progress, cancelled):
            self.assertEqual(self.job.target, 100)
            self.assertEqual(self.job.generation, 0)
            self.assertIsNone(self.job.state["before"])
            self.assertEqual(self.job.request(0, run_id=self.job.view()["run_id"], stop=True), 0)
            raise InterruptedError

        with patch.object(lt.workers, "run_population", cancel):
            self.job.request(2, run_id=0, fresh=True, generations=100)
            self.job.runs.worker.join(5)
        self.assertEqual(self.job.status, "cancelled")
        with patch.object(lt.workers, "run_population", batch), patch.object(lt, "save", side_effect=OSError), \
                self.assertLogs(lt.LOG, "ERROR"):
            self.job.request(2, run_id=0, fresh=True, generations=1)
            self.job.runs.worker.join(5)
        self.assertEqual(self.job.status, "failed")
        self.assertEqual(self.job.view()["run_id"], before["run_id"])
        self.assertEqual(self.job.state["history"], before["history"])
        self.assertEqual(weights(self.job), original)
        self.assertEqual(self.job.path.read_bytes(), previous)
        archive, = self.directory.glob("linked-training-*.bin")
        self.assertEqual(archive.read_bytes(), previous)
        with patch.object(lt.workers, "run_population", batch):
            self.job.request(2, run_id=0, fresh=True, generations=1)
            self.job.runs.worker.join(5)
        self.assertEqual(self.job.status, "completed")
        self.assertEqual(self.job.generation, 1)
        self.assertEqual(archive.read_bytes(), previous)

    def test_legacy_summaries_continue_without_inventing_old_trials(self):
        self.run_job(self.job, 1)
        state = self.job.state.copy()
        del state["matrices"]
        lt.save(self.job.path, self.job.population, state)
        job = lt.Training(Runs(self.directory), None, _read)
        self.assertIsNone(job.view()["detail"])
        self.run_job(job, 1)
        self.assertEqual(job.view()["available"], [2])
        self.assertIsNone(job.view("1")["detail"])
        self.assertEqual(job.view()["holdouts"], ["validation"])

    def test_matrix_checks_draws_summary_and_upgraded_reward(self):
        def rewards(runtime, population, draws, progress, cancelled):
            def report(i, total, case):
                if case["first_won"]:
                    case.update(card_taken="TREMBLE", card_upgrades=1)
                progress(i, total, case)
            return batch(runtime, population, draws, report, cancelled)

        self.run_job(self.job, 1, rewards)
        saved = self.job.path.read_bytes()
        restored = lt.Training(Runs(self.directory), None, _read)
        cases = restored.view()["detail"]["cases"]
        self.assertTrue(any(c.get("card_upgrades") == 1 for c in cases))
        for bad in ({"draw_seed": 9000}, {"enemy_points": 1}, {"card_upgrades": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                corrupted = [cases[0] | bad, *cases[1:]]
                lt.save(self.job.path, restored.population, restored.state | {"matrices": {"1": corrupted}})
            self.assertEqual(self.job.path.read_bytes(), saved)

    def test_reward_rejects_duplicate_id_and_false_defeat(self):
        case = fixture(1, lt.SEEDS[0], 10, 2)
        self.assertEqual(lt._verified_case(case)["enemy_points"], 2)
        with self.assertRaises(ValueError):
            lt._verified_case(case | {"enemy_points": 3})
        case["fights"][0]["outcomes"][1]["combat_id"] = 0
        with self.assertRaises(ValueError):
            lt._verified_case(case)

    def test_interrupted_validation_resumes_without_more_breeding(self):
        def run(runtime, population, draws, progress, cancelled):
            if draws == lt.HOLDOUT and self.job.generation:
                raise RuntimeError("validation failed")
            return batch(runtime, population, draws, progress, cancelled)

        with self.assertLogs(lt.LOG, "ERROR"):
            self.run_job(self.job, 1, run)
        self.assertEqual(self.job.status, "failed")
        self.assertEqual(self.job.generation, 1)
        restored = lt.Training(Runs(self.directory), None, _read)
        self.assertEqual(restored.status, "interrupted")
        with patch.object(lt, "_breed", side_effect=AssertionError):
            self.run_job(restored, 5)
        self.assertEqual(restored.status, "completed")
        self.assertEqual(restored.state["validated_generation"], 1)
        self.assertEqual(weights(restored), weights(self.job))

    def test_failed_commit_does_not_publish_children(self):
        self.run_job(self.job, 1)
        saved = self.job.path.read_bytes()
        original = weights(self.job)
        with patch.object(lt, "save", side_effect=OSError), self.assertLogs(lt.LOG, "ERROR"):
            self.run_job(self.job, 1)
        self.assertEqual(weights(self.job), original)
        self.assertEqual(self.job.path.read_bytes(), saved)
        self.assertEqual(self.job.generation, 1)
