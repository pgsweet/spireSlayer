"""Schedule V6 on verified training history, never on assessment outcomes."""

from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from src import act_worker as worker
from src.training import practice_maps as practice


POOL = worker.PPO_POOL


def case(seed, depth, room="Monster", *, victory=False):
    acts = [dict(route=[dict(point_type="Boss")], cleared=True) for _ in range(depth - 1)]
    acts.append(dict(route=[dict(point_type=room)], cleared=victory))
    return dict(seed=seed, acts=acts, outcome="victory" if victory else "death")


def summary(cases):
    late = {i: sorted({c["seed"] for c in cases if len(c["acts"]) >= i}) for i in (2, 3)}
    return dict(_late=late, **practice.summary(cases))


def schedule(history, *, run=17, retry=0):
    return practice.maps(POOL, run, len(history) + 1, retry, history)


class PracticeMapTests(TestCase):
    def test_two_losses_in_an_act_get_priority_over_reach_or_one_loss(self):
        # First find a map in each group that misses the ordinary shuffled cut.
        games = [case(seed, 3 if i < 20 else 2) for i, seed in enumerate(POOL[:40])]
        baseline = [summary(games)] * 2
        seeds, width = schedule(baseline)
        self.assertEqual(width, 16)
        self.assertEqual(len(set(seeds[:width]) & set(POOL[:20])), 8)
        excluded = [next(i for i in group if POOL[i] not in seeds[:width])
                    for group in (range(20), range(20, 40))]
        for i, depth, room in zip(excluded, (3, 2), ("Elite", "Boss"), strict=True):
            games[i] = case(POOL[i], depth, room)
        losses = summary(games)
        self.assertEqual(schedule([baseline[0], losses]), (seeds, width))
        focused, width = schedule([losses, losses])
        self.assertIn(POOL[excluded[0]], focused[:8])
        self.assertIn(POOL[excluded[1]], focused[8:width])
        games[excluded[0]] = case(POOL[excluded[0]], 3, "Boss", victory=True)
        self.assertNotIn(POOL[excluded[0]], schedule([losses, summary(games)])[0][:width])

    def test_missing_or_short_history_reassigns_unused_slots(self):
        self.assertEqual(schedule([])[1], 0)
        history = [summary([case(POOL[0], 1, "Boss"), case(POOL[1], 2, "Elite"),
                            case(POOL[2], 3), case(worker.TRAINING_POOL[0], 3, "Boss")])]
        seeds, width = schedule(history)
        self.assertEqual((seeds[:width], width), ([POOL[2], POOL[1]], 2))
        del history[0]["_practice"]
        self.assertEqual(schedule(history), (seeds, width))
        history.append(summary([case(seed, 2) for seed in POOL[3:40]]))
        self.assertEqual(schedule(history)[1], 16)
        self.assertEqual(schedule(history + [summary([])] * 25)[1], 0)
        all_deep = [summary([case(seed, 3) for seed in POOL[:40]])]
        seeds, width = schedule(all_deep)
        self.assertEqual(width, 16)
        self.assertTrue(set(seeds[:width]) <= set(POOL[:40]))

    def test_distinct_uniform_tail_and_all_seven_reserves_replay_exactly(self):
        cases = [case(seed, 2 if i % 2 else 3, "Elite") for i, seed in enumerate(POOL[:40])]
        history = [summary(cases)] * 25
        before = deepcopy(history)
        seen = set()
        digest = sha256()
        for retry in range(worker.PPO_RESERVES + 1):
            seeds, width = schedule(history, retry=retry)
            self.assertEqual((len(set(seeds)), width), (40, 16))
            self.assertTrue(set(seeds) <= set(POOL))
            self.assertTrue(seen.isdisjoint(seeds))
            self.assertEqual(schedule([summary(cases[::-1])] * 25, retry=retry), (seeds, width))
            seen.update(seeds)
            digest.update("".join(seeds).encode())
        self.assertEqual(len(seen), 320)
        # Checkpoint validation reconstructs this exact order, including reserve slots.
        self.assertEqual(digest.hexdigest(), "a6fab63cdabe42dab4bb3d2c28de0fb18d9f91de5e7b3965a8c169730beae8d8")
        self.assertEqual(history, before)
        self.assertNotEqual(schedule(history), schedule(history, run=18))

    def test_cannot_inject_evaluation_maps_or_reuse_invalid_schedule(self):
        for seed in (worker.HOLDOUTS[0], worker.PPO_HOLDOUTS[-1], worker.PPO_TEST_MAPS[10], "SPIREP500"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                schedule([summary([case(seed, 3, "Elite")])])
            with self.assertRaises(ValueError):
                practice.maps((*POOL[1:], seed), 17, 1, 0, [])
        for n, retry in ((2, 0), (1, True), (1, -1), (1, 8)):
            with self.assertRaises(ValueError):
                practice.maps(POOL, 17, n, retry, [])
