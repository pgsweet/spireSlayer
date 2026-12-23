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

    def test_species_checkpoint_round_trip_frozen_read_and_resume(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(None)))
        self.enterContext(patch.object(act_worker, "run_population", simulate))
        job = training.ActTraining(Runs(folder), (None,))
        run = job.request(0, 0, generations=1, fresh=True, population_size=50, embeddings=True, adaptive=True)
        job.runs.worker.join(30)
        self.assertEqual(job.status, "completed", job.error)
        view = job.view()
        self.assertEqual((view["networks"], view["population_size"], view["done"], view["total"]), (50, 50, 100, 100))
        self.assertTrue(view["species_enabled"])
        row = view["history"][0]
        self.assertNotIn("_lineage", row)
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
