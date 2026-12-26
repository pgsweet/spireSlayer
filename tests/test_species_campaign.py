"""Integration checks for the campaign scheduler, persistence and frozen evaluation."""

from contextlib import closing, nullcontext
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_training as training, act_worker, campaign, holdout
from src.dashboard import Runs
from src.frozen_champion import load_champion
from tests.check_act_speed import snapshot
from tests.test_act_speed import campaign_case


def simulate(runtime, parents, draw, progress, cancelled, *, seeds):
    for i, (seed, slot) in enumerate(product(seeds, range(len(parents))), 1):
        case = campaign_case(seed, draw, slot, track=True)
        # Give the highest slot a verified advantage on both maps.
        if slot == len(parents) - 1:
            case.update(points=2, fitness=60)
            case["acts"][0]["kills"] = 2
        progress(i, len(seeds) * len(parents), case)


class SpeciesCampaignTests(TestCase):
    def test_shared_menu_curriculum_calibrates_only_on_commit_and_resumes(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), (None,))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(None)))

        def instrument(runtime, parents, draw, progress, cancelled, *, seeds):
            def offer(i, total, case):
                case["metrics"]["reward_fights"] = int(
                    case["network"] < act_worker.TRAINING_POOL.index(case["seed"]))
                progress(i, total, case)
            simulate(runtime, parents, draw, offer, cancelled, seeds=seeds)

        self.enterContext(patch.object(act_worker, "run_population", instrument))
        panel = [campaign_case(seed, training.qualification.DRAW, 24, track=True)
                 for seed in act_worker.TRAINING_POOL]
        self.enterContext(patch.object(training.qualification, "evaluate", return_value=panel))
        for kwargs in [dict(embeddings=False, population_size=25), dict(embeddings=True)]:
            with self.assertRaises(ValueError):
                job.request(0, 0, fresh=True, generations=9, reward_curriculum=True, **kwargs)
        run = job.request(0, 0, fresh=True, generations=9, population_size=25,
                          embeddings=True, reward_curriculum=True)
        job.runs.worker.join(60)
        self.assertEqual(job.status, "completed", job.error)
        self.assertTrue(job.view()["reward_curriculum"])
        self.assertEqual(job.exposure, ())
        with patch.object(job.store, "save", side_effect=sqlite3.OperationalError):
            with self.assertRaises(training.CheckpointFailure):
                job._generation(None)
        self.assertEqual((job.generation, job.exposure), (9, ()))
        resumed = training.ActTraining(Runs(folder), (None,))
        self.assertEqual(resumed.request(9, run, generations=2), run)
        resumed.runs.worker.join(60)
        self.assertEqual(resumed.status, "completed", resumed.error)
        totals = tuple(range(20))
        self.assertEqual(resumed.exposure, totals)
        pair = training.curriculum.reward_pair(run, 11, totals)
        self.assertCountEqual(resumed.view()["seeds"], pair)
        self.assertEqual(resumed.view()["metrics"]["reward_fights"],
                         sum(act_worker.TRAINING_POOL.index(s) for s in pair))
        loaded = training.ActTraining(Runs(folder), (None,))
        self.assertEqual(loaded.view(), resumed.view())
        self.assertEqual(loaded.view()["upcoming"], list(training.curriculum.reward_pair(run, 12, totals)))
        self.assertEqual(snapshot(folder, include_archive=True)[-2:], (totals, False))
        self.assertIsInstance(load_champion(folder)[0], training.act_policy.MenuPolicy)
        self.assertTrue(all(isinstance(m, training.act_policy.MenuPolicy) for m in loaded.population))
        self.assertEqual(training.generation_seeds(run, 101, True, archive=True, exposure=totals),
                         training.generation_seeds(run, 101, True, archive=True))
        with closing(sqlite3.connect(job.store.path)) as db, db:
            spec = json.loads(db.execute("SELECT spec FROM active").fetchone()[0])
            spec["exposure"][0] += 1
            db.execute("UPDATE active SET spec=?", (training._json(spec),))
        with self.assertRaises(ValueError):
            snapshot(folder)
        with self.assertRaises(ValueError):
            load_champion(folder)
        with self.assertRaises(ValueError):
            training.ActTraining(Runs(folder), (None,))

    def test_archive_breeding_crosses_capacity_and_replays_after_reload(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), (None,))
        job.run_id, job.target, job.species_size = 19, 11, 25
        job.archive = job.selective = job.adaptive = True
        self.enterContext(patch.object(act_worker, "run_population", simulate))
        panel = [campaign_case(seed, training.qualification.DRAW, 24, track=True)
                 for seed in act_worker.TRAINING_POOL]
        self.enterContext(patch.object(training.qualification, "evaluate", return_value=panel))
        for i in range(10):
            if job.population:
                job.population[-1] = training.act_policy.policy(100+i)
            job._generation(None)
        origins = job.history[-1]["_lineage"]["next_origins"]
        self.assertEqual(sum(o.startswith("archive ") for o in origins), 5)
        resumed = training.ActTraining(Runs(folder), (None,))
        self.assertEqual(resumed.history, job.history)
        with patch.object(job.store, "save"):
            job._generation(None)
        with patch.object(resumed, "_archive_parent", side_effect=ValueError("bad archive")):
            with self.assertRaisesRegex(ValueError, "bad archive"):
                resumed._generation(None)
        self.assertEqual(resumed.store.load()[3], resumed.history)
        resumed._generation(None)
        self.assertEqual(job.history, resumed.history)
        self.assertEqual(resumed.store.load()[3], resumed.history)
        for a, b in zip(job.population, resumed.population, strict=True):
            self.assertEqual(act_worker.pack_policy(a), act_worker.pack_policy(b))

    def test_selective_evaluation_uses_verified_clone_for_unretained_winner(self):
        from src import measurements
        from src.frozen_champion import WeightsEvicted

        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), (None,))
        job.run_id, job.target, job.species_size, job.selective = 17, 3, 25, True
        self.enterContext(patch.object(act_worker, "run_population", simulate))
        self.enterContext(patch.object(measurements, "INTERVAL", 1))
        panel = [campaign_case(seed, training.qualification.DRAW, 24, track=True)
                 for seed in act_worker.TRAINING_POOL]
        self.enterContext(patch.object(training.qualification, "evaluate", return_value=panel))
        job._generation(None)
        # An unchanged winner stays archived under its first appearance.
        job.population[-1] = job.population[0]
        job._generation(None)
        self.assertFalse(job.history[-1]["weights_saved"])
        header, _ = measurements._frozen(folder, job.run_id, 2)
        self.assertEqual(header["policy"], job.history[-1]["_model_hash"])
        with closing(sqlite3.connect(job.store.path)) as db, db:
            db.execute("UPDATE population SET digest=zeroblob(32) WHERE slot=0")
        with self.assertRaisesRegex(ValueError, "clone mismatch"):
            measurements._frozen(folder, job.run_id, 2)
        job._generation(None)
        with self.assertRaises(WeightsEvicted):
            measurements._frozen(folder, job.run_id, 2)

    def test_profiles_use_evidence_by_slot_and_keep_forced_elites_out_of_choices(self):
        cases = [campaign_case(training.SEEDS[0], 20001, slot, track=True) for slot in (2, 1, 0)]
        cases[0]["metrics"].update(elite_forced=1, relic_offered=2, relic_taken=1, relic_skipped=1)
        cases[0]["acts"][0].update(route=[dict(point_type="Elite"), dict(point_type="Boss")], cleared=True)
        cases[0]["acts"].append(dict(route=[dict(point_type="Monster")], cleared=False))
        cases[2]["metrics"].update(elite_offered=3, elite_taken=1, shop_offered=4, shop_bought=1)
        cases[2]["deck"].append(dict(model_id="X", upgrades=1))
        profiles = training.campaign_metrics.species_profiles(cases, [7, 9, 7])
        self.assertEqual(profiles[7], dict(trials=2, elite_offered=3, elite_taken=1, shop_offered=4,
                         shop_bought=1, relic_offered=2, relic_taken=1, deck_cards=3, floors=3,
                         bosses=1, wins=1, steps=14))
        self.assertEqual((profiles[9]["trials"], profiles[9]["elite_offered"]), (1, 0))
        del cases[1]["metrics"]
        with self.assertRaises(ValueError):
            training.campaign_metrics.species_profiles(cases, [7, 9, 7])

    def test_mean_first_and_qualified_archive(self):
        scores = [(1, 100), (0, 110), (1, 110)]
        self.assertEqual(training.selection_scores(scores, True), [(100, 1), (110, 0), (110, 1)])
        self.assertEqual(training.selection_scores(scores, False), scores)
        archive = training.champion_archive

        def row(n, score, clears=0):
            return dict(generation=n, _model_hash=str(n), fitness=1000-n, clears=4,
                        qualification=dict(fitness=score, clears=clears, maps=20))

        prior = [row(i, i) for i in range(1, 11)]
        self.assertEqual(archive.breakthrough(prior, row(11, 11)), 4)
        self.assertEqual(archive.breakthrough(prior, row(11, 9, 1)), 2)
        self.assertEqual(archive.breakthrough(prior, row(11, 2)), 1.5)
        self.assertEqual(archive.breakthrough(prior, row(11, 1)), 1)
        self.assertEqual(archive.breakthrough(prior, row(1, 12)), 1)
        self.assertEqual(archive.top(prior + [row(11, 10)])[0], prior[-1])

    def test_species_checkpoint_round_trip_frozen_read_and_resume(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(None)))
        self.enterContext(patch.object(act_worker, "run_population", simulate))
        def qualify(runtime, model, network, cancelled):
            return [campaign_case(seed, training.qualification.DRAW, network, track=True)
                    for seed in act_worker.TRAINING_POOL]

        self.enterContext(patch.object(training.qualification, "evaluate", qualify))
        job = training.ActTraining(Runs(folder), (None,))
        run = job.request(0, 0, generations=1, fresh=True, population_size=50, embeddings=True, adaptive=True)
        job.runs.worker.join(30)
        self.assertEqual(job.status, "completed", job.error)
        view = job.view()
        self.assertEqual((view["networks"], view["population_size"], view["done"], view["total"]), (50, 50, 100, 100))
        self.assertTrue(view["species_enabled"])
        row = view["history"][0]
        self.assertNotIn("_lineage", row)
        self.assertTrue(view["selective"])
        self.assertTrue(view["archive_breeding"])
        self.assertEqual(view["schedule"], ((100, 2), (250, 3), (400, 5), (1000, 10)))
        self.assertEqual((row["bottom_fitness"], row["top_fitness"]), (60, 72))
        self.assertEqual(row["qualification"], dict(maps=20, fitness=600, clears=0))
        self.assertEqual(row["network"], 49)
        self.assertEqual(row["species_id"], view["detail"]["members"][49])
        self.assertEqual(sum(g["size"] for g in row["species"]), 50)
        self.assertTrue(all(g["profile"]["trials"] == 2 * g["size"] for g in row["species"]))
        self.assertEqual(len(view["detail"]["members"]), 50)
        self.assertAlmostEqual(row["avg_fitness"], 61.2)
        self.assertEqual(len(snapshot(folder)[2]), 50)
        model, info = load_champion(folder)
        self.assertEqual(info["network"], 49)
        self.assertEqual(act_worker.pack_policy(model), act_worker.pack_policy(job.population[0]))
        self.assertEqual(next(holdout.candidates(folder, 1))[0], info)
        resumed = training.ActTraining(Runs(folder), (None,))
        self.assertEqual(resumed.view(), view)
        with self.assertRaises(ValueError):
            resumed.request(1, run, generations=1, population_size=25)
        with patch.object(training.qualification, "evaluate", return_value=[]):
            with self.assertRaises(ValueError):
                resumed._generation(None)
        self.assertEqual(resumed.store.load()[3], job.history)
        self.assertEqual(resumed.generation, 1)
        # Compare the actual next children across a reload without saving twice.
        with patch.object(job.store, "save"):
            job._generation(None)
        self.assertEqual(resumed.request(1, run, generations=1), run)
        resumed.runs.worker.join(30)
        self.assertEqual(resumed.status, "completed", resumed.error)
        self.assertEqual(job.history, resumed.history)
        for a, b in zip(job.population, resumed.population, strict=True):
            self.assertEqual(act_worker.pack_policy(a), act_worker.pack_policy(b))
        self.assertEqual(resumed.view(1)["detail"], view["detail"])
        self.assertEqual(resumed.view(), training.ActTraining(Runs(folder), (None,)).view())
        resumed._publish_measurement(dict(generation=2))
        self.assertEqual(resumed.measurements[-1]["trials"], 200)
        with closing(sqlite3.connect(job.store.path)) as db:
            # A valid checksum does not legitimize a missing species member.
            raw, packed = db.execute("SELECT cases,model FROM champions WHERE gen=2").fetchone()
            record = json.loads(raw)
            record["lineage"]["members"].pop()
            changed = training._json(record)
            with db:
                db.execute("UPDATE champions SET cases=?, digest=? WHERE gen=2",
                           (changed, sha256(changed.encode() + packed).digest()))
            with self.assertRaises(ValueError):
                resumed.store.load()
            with self.assertRaises(ValueError):
                load_champion(folder, 2)

    def test_large_matrices_require_exact_slots_and_complete_matching_maps(self):
        seeds = training.generation_seeds(9, 601, True)
        cases = [campaign_case(seed, 20601, i) for seed, i in product(seeds, range(100))]
        scores, best = training.evaluate(9, 601, cases, seeds=seeds, size=100)
        self.assertEqual(len(scores), 100)
        self.assertEqual(best["avg_fitness"], 600)
        for bad in (cases[:-1], cases[1:] + [cases[-1]], cases[:-1] + [dict(cases[-1], network=100)]):
            with self.assertRaises(ValueError):
                training.evaluate(9, 601, bad, seeds=seeds, size=100)
        with self.assertRaises(ValueError):
            training.evaluate(9, 601, cases, seeds=seeds)
        with self.assertRaises(ValueError):
            training.evaluate(9, 601, cases[:1000], seeds=seeds, size=50)

    def test_high_slot_requests_only_for_campaign_or_holdout(self):
        data = act_worker.pack_policy(training.act_policy.policy(7))
        request = [training.SEEDS[0], 42, 99, training.act_policy.VERSION, sha256(data).hexdigest(), data]
        with self.assertRaises(ValueError):
            act_worker._trial(self.fail, None, request)
        with patch("tests.check_act_pilot.play", return_value={}) as play:
            campaign.frozen_request(None, request)
            self.assertEqual(play.call_args.kwargs["network"], 99)
            request[0] = act_worker.HOLDOUTS[0]
            act_worker._trial(play, None, request, holdout=True)
            self.assertEqual(play.call_args.kwargs["network"], 99)
            request[2] = 100
            with self.assertRaises(ValueError):
                act_worker._trial(self.fail, None, request, holdout=True)
