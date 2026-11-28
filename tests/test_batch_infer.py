"""Offline tests: a fake client stands in for the API, so nothing is sent.

Run: python3 -m unittest discover -s tests -v
"""

import datetime as dt
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import batch_infer as bi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Crash(Exception):
    pass


class FakeBatches:
    def __init__(self, outer):
        self.o = outer

    def create(self, requests):
        requests = list(requests)
        if self.o.crash_after_create:
            self.o.crash_after_create = False
            self._store(requests)
            raise Crash("simulated crash after the server accepted the batch")
        return self._store(requests)

    def _store(self, requests):
        bid = f"msgbatch_{len(self.o.batches):04d}"
        self.o.batches[bid] = {
            "requests": requests,
            "created_at": dt.datetime.now(dt.timezone.utc),
            "status": "in_progress",
        }
        self.o.create_calls += 1
        return self._obj(bid)

    def _obj(self, bid):
        b = self.o.batches[bid]
        n = len(b["requests"])
        ended = b["status"] == "ended"
        counts = dict(processing=0 if ended else n, succeeded=n if ended else 0, errored=0, canceled=0, expired=0)
        rc = NS(**counts, model_dump=lambda: dict(counts))
        return NS(
            id=bid,
            processing_status=b["status"],
            request_counts=rc,
            created_at=b["created_at"],
            ended_at=b["created_at"] if ended else None,
            expires_at=b["created_at"] + dt.timedelta(hours=24),
        )

    def list(self, limit=20):
        return [self._obj(b) for b in sorted(self.o.batches, reverse=True)]

    def retrieve(self, bid):
        return self._obj(bid)

    def results(self, bid):
        for r in self.o.batches[bid]["requests"]:
            yield self.o.result_for(r)


class FakeClient:
    def __init__(self):
        self.batches = {}
        self.create_calls = 0
        self.crash_after_create = False
        self.messages = NS(batches=FakeBatches(self), count_tokens=lambda **kw: NS(input_tokens=200))

    def with_options(self, **kw):
        return self

    def end_all(self):
        for b in self.batches.values():
            b["status"] = "ended"

    def result_for(self, req):
        cid = req["custom_id"]
        n = int(cid.split("-")[1])
        def msg(text, stop="end_turn"):
            return NS(
                type="succeeded",
                message=NS(stop_reason=stop, content=[NS(type="text", text=text)], model="claude-haiku-5-5",
                           usage=NS(input_tokens=200, output_tokens=40), stop_details=None),
            )
        good = json.dumps({"category": "billing", "sentiment": "negative", "summary": "x"})
        if n == 1:
            return NS(custom_id=cid, result=NS(type="errored", error=NS(error=NS(type="api_error", message="boom"))))
        if n == 2:
            return NS(custom_id=cid, result=NS(type="expired"))
        if n == 3:
            return NS(custom_id=cid, result=msg(json.dumps({"category": "nope", "sentiment": "neutral", "summary": "x"})))
        if n == 4:
            return NS(custom_id=cid, result=msg("{not json"))
        if n == 5:
            return NS(custom_id=cid, result=msg(good, stop="max_tokens"))
        return NS(custom_id=cid, result=msg(good))


class BatchInferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.inp = self.dir / "in.jsonl"
        with self.inp.open("w") as f:
            for i in range(25):
                f.write(json.dumps({"id": f"ex-{i:04d}", "text": f"msg {i}", "extra": i}) + "\n")
        self.out = self.dir / "out"
        self.fake = FakeClient()
        self.patch = mock.patch.object(bi, "make_client", lambda *a, **k: self.fake)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def run_cli(self, *args):
        return bi.main([args[0], "--input", str(self.inp), "--task", str(ROOT / "tasks/classify.json"),
                        "--out-dir", str(self.out), *args[1:]])

    def manifest(self):
        return json.loads((self.out / "manifest.json").read_text())

    def test_submit_is_idempotent_and_chunks(self):
        self.assertEqual(self.run_cli("submit", "--sample", "10", "--max-requests", "4"), 0)
        self.assertEqual(self.fake.create_calls, 3)  # 4 + 4 + 2
        self.assertEqual(self.run_cli("submit", "--sample", "10", "--max-requests", "4"), 0)
        self.assertEqual(self.fake.create_calls, 3)  # rerun sent nothing
        # Growing the selection only submits the new rows.
        self.assertEqual(self.run_cli("submit", "--max-requests", "100"), 0)
        self.assertEqual(self.fake.create_calls, 4)
        m = self.manifest()
        self.assertEqual(len(m["rows"]), 25)
        self.assertEqual(len(m["chunks"][-1]["custom_ids"]), 15)
        sent = [r["custom_id"] for b in self.fake.batches.values() for r in b["requests"]]
        self.assertEqual(len(sent), len(set(sent)))

    def test_cost_gate_refuses(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_cli("submit", "--max-cost", "0.000001")
        self.assertEqual(cm.exception.code, 1)
        self.assertEqual(self.fake.create_calls, 0)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_crash_mid_create_reconciles_without_double_submit(self):
        self.fake.crash_after_create = True
        with self.assertRaises(Crash):
            self.run_cli("submit", "--sample", "5")
        self.assertEqual(self.manifest()["chunks"][0]["status"], "submitting")
        self.assertEqual(self.run_cli("submit", "--sample", "5"), 0)
        self.assertEqual(self.fake.create_calls, 1)  # recovered, not resubmitted
        ch = self.manifest()["chunks"][0]
        self.assertEqual(ch["status"], "submitted")
        self.assertTrue(ch["reconciled"])

    def test_config_change_refused(self):
        self.run_cli("submit", "--sample", "3")
        with self.assertRaises(SystemExit):
            self.run_cli("submit", "--sample", "3", "--model", "claude-sonnet-5-5")

    def test_collect_joins_validates_and_requeues(self):
        self.run_cli("submit", "--max-requests", "10")
        self.assertEqual(self.run_cli("poll"), 3)  # not ended yet
        self.fake.end_all()
        self.assertEqual(self.run_cli("poll"), 0)
        self.assertEqual(self.run_cli("collect"), 0)
        res = [json.loads(l) for l in (self.out / "results.jsonl").read_text().splitlines()]
        rq = [json.loads(l) for l in (self.out / "requeue.jsonl").read_text().splitlines()]
        self.assertEqual(len(res), 20)
        self.assertEqual(len(rq), 5)
        self.assertEqual({r[bi.REQUEUE_KEY]["reason"] for r in rq}, {"errored", "expired", "invalid"})
        self.assertIn("extra", res[0])  # original fields joined back
        self.assertEqual(res[0]["output"]["category"], "billing")
        # requeue file is valid input for a fresh run
        recs = bi.read_records(str(self.out / "requeue.jsonl"), None)
        self.assertNotIn(bi.REQUEUE_KEY, recs[0])

    def test_custom_id_sanitizing(self):
        self.assertEqual(bi.custom_id_for("abc-1_2"), "abc-1_2")
        weird = bi.custom_id_for("row/1 with spaces")
        self.assertRegex(weird, bi.CUSTOM_ID_RE)
        self.assertEqual(weird, bi.custom_id_for("row/1 with spaces"))
        self.assertRegex(bi.custom_id_for("x" * 100), bi.CUSTOM_ID_RE)


if __name__ == "__main__":
    unittest.main()
