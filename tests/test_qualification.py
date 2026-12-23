"""Qualification exercises restricted lane scheduling with fake hosts only."""

from contextlib import contextmanager
from hashlib import sha256
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from src import act_worker as worker, qualification
from tests.test_act_speed import campaign_case


class QualificationTests(TestCase):
    def setUp(self):
        self.model = worker.act.policy(7, embeddings=True)
        self.cancelled = Event()
        self.requests = []
        self.lanes = self.enterContext(worker._Lanes(("root", "build", "pin"), 3, campaign=True))
        self.enterContext(patch.object(worker.bridge, "verify_sources"))
        self.enterContext(patch.object(worker.bridge, "_host_digest", return_value="pin"))

        @contextmanager
        def launch(root, directory, *, act, pooled, campaign):
            self.assertTrue(act and pooled and campaign)
            yield self.send

        self.enterContext(patch.object(worker.bridge, "_lane", launch))

    def send(self, request):
        self.requests.append(request)
        seed, draw, network, _, digest, _ = request
        return [campaign_case(seed, draw, network, track=True), digest]

    def evaluate(self, network=35):
        return qualification.evaluate(self.lanes, self.model, network, self.cancelled)

    def test_complete_ordered_pool_with_one_snapshot(self):
        rows = self.evaluate()
        self.assertEqual([r["seed"] for r in rows], list(worker.TRAINING_POOL))
        self.assertEqual(len(self.requests), 20)
        self.assertFalse(set(worker.HOLDOUTS).intersection(r["seed"] for r in rows))
        data = worker.pack_policy(self.model)
        for _, draw, slot, version, digest, payload in self.requests:
            self.assertEqual((draw, slot, version), (84001, 35, worker.act.EMBEDDING_VERSION))
            self.assertEqual(digest, sha256(data).hexdigest())
            self.assertEqual(payload, data)

    def test_rejects_invalid_inputs_before_sending(self):
        for slot in (-1, True, max(worker.species.SIZES)):
            with self.assertRaises(ValueError):
                self.evaluate(slot)
        self.lanes.campaign = False
        with self.assertRaises(ValueError):
            self.evaluate()
        self.lanes.campaign = True
        list(self.model._parameters())[0].flat[0] = float("nan")
        with self.assertRaises(ValueError):
            self.evaluate()
        self.assertFalse(self.requests)

    def test_summary_requires_one_complete_matching_panel(self):
        rows = self.evaluate()
        self.assertEqual(qualification.summary(rows, 35),
                         dict(fitness=20 * rows[0]["fitness"], clears=0, maps=20))
        for bad in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1],
                    rows[:-1] + [dict(rows[-1], draw=12)],
                    rows[:-1] + [dict(rows[-1], network=1)],
                    rows[:-1] + [dict(rows[-1], fitness=99999)]):
            with self.assertRaises(ValueError):
                qualification.summary(bad, 35)

    def test_rejects_bad_result_even_on_last_map(self):
        send = self.send

        def altered(request):
            reply = send(request)
            if request[0] == worker.TRAINING_POOL[-1]:
                change(reply)
            return reply

        self.send = altered
        for change in (lambda reply: reply.reverse(), lambda reply: reply[0].update(network=2),
                       lambda reply: reply[0].update(acts=[])):
            with self.assertRaises(ValueError):
                self.evaluate()

    def test_cancel_at_final_reply_discards_all_results(self):
        self.lanes = self.enterContext(worker._Lanes(("root", "build", "pin"), 1, campaign=True))
        send = self.send

        def stop(request):
            result = send(request)
            if len(self.requests) == 20:
                self.cancelled.set()
            return result

        self.send = stop
        with self.assertRaises(InterruptedError):
            self.evaluate()
        with self.assertRaises(InterruptedError):
            self.evaluate()
        self.assertEqual(len(self.requests), 20)

    def test_exchange_failure_recycles_lane_before_retry(self):
        self.lanes = self.enterContext(worker._Lanes(("root", "build", "pin"), 1, campaign=True))
        send = self.send

        def fail_once(request):
            if request[0] == worker.TRAINING_POOL[0]:
                raise OSError("broken exchange")
            return send(request)

        self.send = fail_once
        with self.assertRaises(worker.TrialFailure) as failure:
            self.evaluate()
        self.assertEqual(failure.exception.seed, worker.TRAINING_POOL[0])
        self.assertEqual(self.lanes.lanes[0]["count"], 0)
        self.send = send
        self.assertEqual(len(self.evaluate()), 20)
