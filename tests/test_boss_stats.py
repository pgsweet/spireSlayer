"""Synthetic boss segments and historical campaign metrics only."""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from src.training import boss_stats, campaign_metrics
from tests.test_act_policy import boss_trace


def fight(loss):
    frames = boss_trace(loss=loss)
    frames[1]["observation"]["combat"]["creatures"].pop()
    if loss:
        # A later add with a different combat ID must not count as boss HP.
        enemies = frames[-1]["observation"]["combat"]["creatures"]
        enemies[1]["hp"] = 5
    return frames


def trial(loss, *, tracked=True):
    metrics = campaign_metrics.Metrics()
    metrics.floors = [[2]]
    metrics.held = [{"R", "S"}]
    if tracked:
        metrics.record_boss(fight(loss))
    stage = dict(boss="A", cleared=not loss, elites=0, route=[dict(point_type="Boss")])
    return dict(metrics=metrics.summary(), acts=[stage])


class BossStatsTests(TestCase):
    def test_verified_campaign_collects_one_row_per_boss_and_preserves_older_replays(self):
        from src import campaign
        from tests.test_campaign import campaign as frames_for, policy, play, BUILD

        frames = iter(frames_for(loss=1))

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 frozen campaign v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            return next(frames)

        model = policy(0)
        with patch("tests.check_act_pilot.verify_decision"):
            result = play(call, model, "test", 42, network=0, campaign=True, track=True)
        rows = campaign_metrics.summarize([result])["bosses"]
        self.assertEqual([(r["act"], r["wins"], r["hp"], r["energy"]) for r in rows],
                         [(1, 1, 70, 2), (2, 0, 70, 2)])
        saved = campaign.training_case(deepcopy(result))
        info = dict(generation=1, network=0, cases=[saved])
        fingerprint = sha256(campaign.act_worker.pack_policy(model)).hexdigest()

        def send(request):
            return result, fingerprint

        args = ((None, None, "digest"), model, info, "test", 42)
        with (patch.object(campaign, "verify_sources"),
              patch.object(campaign.benchmark_worker, "_host_digest", return_value="digest"),
              patch.object(campaign.benchmark_worker, "_lane", return_value=nullcontext(send))):
            saved["metrics"]["bosses"][0]["hp"] += 1
            with self.assertRaisesRegex(ValueError, "Saved campaign did not match"):
                campaign.evaluate(*args)
            del saved["metrics"]["bosses"]
            self.assertIn("bosses", campaign.evaluate(*args)["metrics"])
            saved["metrics"]["relic_taken"] += 1
            with self.assertRaisesRegex(ValueError, "Saved campaign did not match"):
                campaign.evaluate(*args)

    def test_damage_tracks_only_initial_solo_enemy_and_uses_defeat_evidence(self):
        for loss, damage in ((True, 8000), (False, 10000)):
            frames = fight(loss)
            original = deepcopy(frames)
            result = boss_stats.snapshot(frames)
            self.assertEqual(result["damage_bp"], damage)
            self.assertEqual(frames, original)
        self.assertIsNone(boss_stats.snapshot(boss_trace(loss=True))["damage_bp"])
        escaped = fight(False)
        escaped[-1]["enemy_outcomes"][0]["outcome"] = "escaped"
        self.assertIsNone(boss_stats.snapshot(escaped)["damage_bp"])

    def test_report_uses_entry_deck_and_pools_energy_over_explicit_end_turns(self):
        win, death = trial(False), trial(True)
        death["metrics"]["bosses"][0].update(energy=1, turns=2, hp=10, cards=["A", "A", "BASH"])
        death["deck"] = [{"model_id": "AFTER"}]
        self.assertEqual(campaign_metrics.summarize([win, death])["bosses"], [
            dict(act=1, boss="A", attempts=2, wins=1, hp=40, damage=90, damage_samples=2,
                 deck=2, relics=2, energy=1, cards=[dict(model_id="A", count=2), dict(model_id="BASH", count=2)])])

    def test_legacy_results_and_unvisited_boss_have_no_invented_samples(self):
        saved = trial(True, tracked=False)
        saved["acts"][0]["damage_bonus"] = 50
        row, = campaign_metrics.summarize([saved])["bosses"]
        self.assertEqual((row["attempts"], row["wins"], row["relics"]), (1, 0, 2))
        for field in ("hp", "damage", "deck", "cards", "energy"):
            self.assertIsNone(row[field])
        saved["acts"][0]["route"][0]["point_type"] = "Monster"
        self.assertEqual(campaign_metrics.summarize([saved])["bosses"], [])

    def test_invalid_or_misplaced_snapshots_rejected(self):
        for bad in (dict(hp=False), dict(cards=[]), dict(turns=0), dict(damage_bp=10001)):
            case = trial(True)
            case["metrics"]["bosses"][0].update(bad)
            with self.assertRaises(ValueError):
                campaign_metrics.summarize([case])
        case = trial(True)
        case["acts"][0]["route"][0]["point_type"] = "Monster"
        with self.assertRaises(ValueError):
            campaign_metrics.summarize([case])
