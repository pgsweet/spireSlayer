"""Synthetic boss segments and historical campaign metrics only."""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from src.training import boss_stats, campaign_metrics, ppo_bosses
from tests.test_act_policy import boss_trace
from tests.test_campaign import campaign as frames_for, policy, play, BUILD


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


def subject(form, *, win=False):
    """Return a full synthetic campaign with a repeated down decision for each revival."""
    frames = frames_for(loss=None if win else 2)
    start, entry, end = frames[-3:]
    for frame in (start, entry, end):
        frame["observation"]["visible"]["boss"] = "TEST_SUBJECT_BOSS"
    start["observation"]["map"]["boss"] = "TEST_SUBJECT_BOSS"
    enemies = entry["observation"]["combat"]["creatures"]
    enemies.pop()
    enemies[1].update(model_id="TEST_SUBJECT", max_hp=100, powers=[dict(model_id="ADAPTABLE_POWER", amount=1)])
    end["enemy_outcomes"] = [dict(combat_id=8, model_id="TEST_SUBJECT", outcome="defeated" if win else "alive")]
    for n in range(2, form + 1):
        down = deepcopy(frames[-2])
        down["transition"] = end["transition"].copy()
        combat = down["observation"]["combat"]
        combat["reviving"] = True
        combat["creatures"][1].update(alive=False, hp=0)
        revived = deepcopy(entry)
        revived["transition"] = end["transition"].copy()
        revived["observation"]["combat"]["creatures"][1].update(max_hp=100 * n, hp=100 * n)
        frames[-1:-1] = [down, deepcopy(down), revived]
    if not win:
        end["observation"]["combat"]["creatures"][1:] = [
            deepcopy(frames[-2]["observation"]["combat"]["creatures"][1])]
    for i, frame in enumerate(frames[1:], 1):
        frame["transition"]["history_length"] = i
    return frames


class BossStatsTests(TestCase):
    def collect(self, rows):
        frames = iter(rows)

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 frozen campaign v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            return next(frames)

        with patch("tests.check_act_pilot.verify_decision"):
            return play(call, policy(0), "test", 42, network=0, campaign=True, track=True)

    def test_verified_campaign_collects_one_row_per_boss_and_preserves_older_replays(self):
        result = self.collect(frames_for(loss=1))
        rows = campaign_metrics.summarize([result])["bosses"]
        self.assertEqual([(r["act"], r["wins"], r["hp"], r["energy"]) for r in rows],
                         [(1, 1, 70, 2), (2, 0, 70, 2)])
        self.check_replay(result)

    def check_replay(self, result):
        from src import campaign

        model = policy(0)
        saved = campaign.training_case(deepcopy(result))
        info = dict(generation=1, network=0, cases=[saved])
        fingerprint = sha256(campaign.act_worker.pack_policy(model)).hexdigest()

        def send(request):
            return result, fingerprint

        args = ((None, None, "digest"), model, info, "test", 42)
        with (patch.object(campaign, "verify_sources"),
              patch.object(campaign.benchmark_worker, "_host_digest", return_value="digest"),
              patch.object(campaign.benchmark_worker, "_lane", return_value=nullcontext(send))):
            entry = saved["metrics"]["bosses"][-1]
            if "phases" in entry:
                entry["phases"] = dict(downed=0, revived=0)
                with self.assertRaisesRegex(ValueError, "Saved campaign did not match"):
                    campaign.evaluate(*args)
                del entry["phases"]
                self.assertIn("phases", campaign.evaluate(*args)["metrics"]["bosses"][-1])
            saved["metrics"]["bosses"][0]["hp"] += 1
            with self.assertRaisesRegex(ValueError, "Saved campaign did not match"):
                campaign.evaluate(*args)
            del saved["metrics"]["bosses"]
            self.assertIn("bosses", campaign.evaluate(*args)["metrics"])
            saved["metrics"]["relic_taken"] += 1
            with self.assertRaisesRegex(ValueError, "Saved campaign did not match"):
                campaign.evaluate(*args)

    def test_subject_revivals_count_once_and_keep_historical_visits_out_of_phase_rates(self):
        cases = [self.collect(subject(i)) for i in (1, 2, 3)]
        cases.append(self.collect(subject(3, win=True)))
        self.assertEqual([c["acts"][-1]["kills"] for c in cases], [0, 0, 0, 1])
        self.check_replay(cases[1])
        legacy = deepcopy(cases[-1])
        del legacy["metrics"]["bosses"][-1]["phases"]
        cases.append(legacy)
        expected = dict(samples=4, downed_once=3, revived_once=3, downed_twice=2, revived_twice=2,
                        wins=1, deaths=[1, 1, 1])
        batch = ppo_bosses.combine([ppo_bosses.summarize(cases[:2]), ppo_bosses.summarize(cases[2:])])
        for report in (batch, campaign_metrics.summarize(cases)["bosses"]):
            self.assertEqual((report[-1]["attempts"], report[-1]["wins"]), (5, 2))
            self.assertEqual(report[-1]["phases"], expected)
        self.assertNotIn("phases", campaign_metrics.summarize([legacy])["bosses"][-1])

    def test_subject_progress_needs_native_revival_and_matching_creature(self):
        frames = subject(2)[-6:]
        original = deepcopy(frames)
        self.assertEqual(boss_stats.snapshot(frames)["phases"], dict(downed=1, revived=1))
        self.assertEqual(frames, original)
        # A change in HP, missing intermediate evidence or a replacement is insufficient.
        self.assertNotIn("phases", boss_stats.snapshot(frames[:2] + frames[-2:]))
        for changes in (dict(combat_id=7), dict(max_hp=100), dict(model_id="OTHER")):
            broken = deepcopy(frames)
            broken[-2]["observation"]["combat"]["creatures"][1].update(changes)
            self.assertNotIn("phases", boss_stats.snapshot(broken))
        # A down on entry can be the first decision. The terminal frame can prove revival.
        self.assertEqual(boss_stats.snapshot([frames[0], *frames[2:4], frames[-1]])["phases"],
                         dict(downed=1, revived=1))
        # Death while the boss is still down cannot establish the next form.
        terminal = frames[-1]
        terminal["enemy_outcomes"][0]["outcome"] = "defeated"
        terminal["observation"]["combat"]["creatures"].pop()
        self.assertEqual(boss_stats.snapshot([*frames[:4], terminal])["phases"], dict(downed=1, revived=0))
        self.assertNotIn("phases", boss_stats.snapshot([*frames[:2], terminal]))

    def test_subject_rejects_misplaced_or_invalid_phase_records(self):
        case = self.collect(subject(3, win=True))
        for bad in (None, dict(downed=3, revived=3), dict(downed=1, revived=2),
                    dict(downed=2, revived=1), dict(downed=True, revived=1)):
            case["metrics"]["bosses"][-1]["phases"] = bad
            with self.assertRaises(ValueError):
                campaign_metrics.summarize([case])
        case["metrics"]["bosses"][-1]["phases"] = dict(downed=2, revived=2)
        case["acts"][-1]["boss"] = "QUEEN_BOSS"
        with self.assertRaises(ValueError):
            campaign_metrics.summarize([case])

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
