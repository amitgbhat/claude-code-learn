#!/usr/bin/env python3
"""Batch inference over a JSONL dataset with Anthropic's Message Batches API.

Subcommands:
    estimate  count tokens and project cost; sends nothing for inference
    submit    chunk rows into batches and submit them (manifest-tracked, rerun-safe)
    poll      show / refresh batch status (optionally wait until all have ended)
    collect   stream results, join on custom_id, validate JSON, write requeue file

See README.md for the full workflow.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

# --------------------------------------------------------------------------- #
# Constants (from https://platform.claude.com/docs/en/build-with-claude/batch-processing)
# --------------------------------------------------------------------------- #

API_MAX_REQUESTS_PER_BATCH = 100_000
API_MAX_BYTES_PER_BATCH = 256 * 1024 * 1024
CUSTOM_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# Batch prices in USD per million tokens (already 50% off standard).
# (input, output, long-prompt threshold or None, long input, long output)
BATCH_PRICES: dict[str, tuple[float, float, int | None, float, float]] = {
    "claude-haiku-5-5": (0.05, 0.25, 100_000, 0.25, 1.25),
    "claude-haiku-4-5": (0.50, 2.50, None, 0, 0),
    "claude-sonnet-5-5": (1.00, 5.00, None, 0, 0),
    "claude-sonnet-5": (1.00, 5.00, None, 0, 0),
    "claude-sonnet-4-6": (1.50, 7.50, None, 0, 0),
    "claude-opus-5-5": (2.00, 10.00, None, 0, 0),
    "claude-opus-5": (2.50, 12.50, None, 0, 0),
    "claude-opus-4-8": (2.50, 12.50, None, 0, 0),
    "claude-fable-5-2": (4.00, 20.00, None, 0, 0),
}

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_INPUT = "data/input.jsonl"
DEFAULT_TASK = "tasks/classify.json"
DEFAULT_OUT = "out"
REQUEUE_KEY = "_requeue"
MANIFEST_VERSION = 1


def die(msg: str, code: int = 2) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# Task config
# --------------------------------------------------------------------------- #


@dataclass
class Task:
    path: str
    system: str
    user_template: str
    schema: dict
    max_tokens: int
    effort: str | None
    est_output_tokens: int
    raw: dict

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True).encode()).hexdigest()[:16]

    def render(self, record: dict) -> str:
        try:
            return self.user_template.format_map(record)
        except KeyError as e:
            die(f"task template needs field {e} but record id={record.get('id')!r} lacks it")
            raise  # unreachable


def load_task(path: str) -> Task:
    try:
        raw = json.loads(Path(path).read_text())
    except FileNotFoundError:
        die(f"task file not found: {path}")
    except json.JSONDecodeError as e:
        die(f"task file {path} is not valid JSON: {e}")
    for k in ("system", "user_template", "schema"):
        if k not in raw:
            die(f"task file {path} is missing required key {k!r}")
    from jsonschema import Draft202012Validator

    Draft202012Validator.check_schema(raw["schema"])
    return Task(
        path=path,
        system=raw["system"],
        user_template=raw["user_template"],
        schema=raw["schema"],
        max_tokens=int(raw.get("max_tokens", 1024)),
        effort=raw.get("effort", "low"),
        est_output_tokens=int(raw.get("est_output_tokens", 300)),
        raw=raw,
    )


def build_params(task: Task, model: str, record: dict, max_tokens: int) -> dict:
    output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": task.schema}}
    if task.effort:
        output_config["effort"] = task.effort
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": task.system,
        "messages": [{"role": "user", "content": task.render(record)}],
        "output_config": output_config,
    }


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #


def read_records(path: str, sample: int | None) -> list[dict]:
    p = Path(path)
    if not p.exists():
        die(f"input not found: {path}")
    records: list[dict] = []
    seen: set[str] = set()
    with p.open() as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                die(f"{path}:{lineno}: invalid JSON: {e}")
            if not isinstance(rec, dict) or "id" not in rec or "text" not in rec:
                die(f"{path}:{lineno}: each record needs 'id' and 'text' fields")
            rec.pop(REQUEUE_KEY, None)  # lets a requeue file be fed straight back in
            rid = str(rec["id"])
            if rid in seen:
                die(f"{path}:{lineno}: duplicate id {rid!r}")
            seen.add(rid)
            records.append(rec)
            if sample is not None and len(records) >= sample:
                break
    if not records:
        die(f"no records in {path}")
    return records


def custom_id_for(row_id: str) -> str:
    """Deterministic, API-legal custom_id. Uses the row id when it is already legal."""
    if CUSTOM_ID_RE.match(row_id) and not row_id.startswith("h-"):
        return row_id
    return "h-" + hashlib.sha256(row_id.encode()).hexdigest()[:40]


# --------------------------------------------------------------------------- #
# Manifest (atomic writes)
# --------------------------------------------------------------------------- #


def manifest_path(out_dir: str) -> Path:
    return Path(out_dir) / "manifest.json"


def load_manifest(out_dir: str) -> dict | None:
    p = manifest_path(out_dir)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_manifest(out_dir: str, manifest: dict) -> None:
    p = manifest_path(out_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    with tmp.open("w") as f:
        json.dump(manifest, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


def make_client(max_retries: int = 5):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        die("ANTHROPIC_API_KEY is not set")
    import anthropic

    return anthropic.Anthropic(max_retries=max_retries)


# --------------------------------------------------------------------------- #
# estimate
# --------------------------------------------------------------------------- #


@dataclass
class Estimate:
    rows: int
    input_tokens: int
    counted_rows: int
    method: str
    expected_output_tokens: int
    max_output_tokens: int
    expected_cost: float
    max_cost: float


def price_for(model: str, args) -> tuple[float, float, int | None, float, float]:
    if args.input_price is not None and args.output_price is not None:
        return (args.input_price, args.output_price, None, 0, 0)
    if model not in BATCH_PRICES:
        die(f"no built-in batch price for {model!r}; pass --input-price and --output-price ($/MTok)")
    return BATCH_PRICES[model]


def row_cost(tokens_in: int, tokens_out: int, price) -> float:
    pin, pout, threshold, long_in, long_out = price
    if threshold is not None and tokens_in > threshold:
        pin, pout = long_in, long_out
    return (tokens_in * pin + tokens_out * pout) / 1_000_000


def count_input_tokens(task: Task, model: str, records: list[dict], args) -> tuple[list[int], int, str]:
    """Returns per-row input token counts, how many were counted exactly, and the method."""
    if args.offline:
        # Rough: ~3.5 chars/token for English plus fixed overhead for system + schema.
        overhead = int(len(task.system + json.dumps(task.schema)) / 3.5) + 50
        return [overhead + int(len(task.render(r)) / 3.5) for r in records], 0, "offline approximation (chars/3.5)"

    client = make_client()
    n_exact = min(len(records), args.max_count_calls)
    exact_idx = list(range(len(records)))
    if n_exact < len(records):
        step = len(records) / n_exact  # even spread across the file
        exact_idx = sorted({int(i * step) for i in range(n_exact)})

    def count(i: int) -> tuple[int, int]:
        p = build_params(task, model, records[i], task.max_tokens)
        resp = client.messages.count_tokens(
            model=p["model"], system=p["system"], messages=p["messages"], output_config=p["output_config"]
        )
        return i, resp.input_tokens

    counts: dict[int, int] = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for done, (i, n) in enumerate(ex.map(count, exact_idx), 1):
            counts[i] = n
            if done % 200 == 0:
                print(f"  counted {done}/{len(exact_idx)}", file=sys.stderr)

    if len(counts) == len(records):
        return [counts[i] for i in range(len(records))], len(counts), "count_tokens (exact, every row)"

    # Extrapolate the rest from tokens-per-char on the counted rows.
    chars = {i: len(task.render(records[i])) for i in range(len(records))}
    overhead = min(counts.values())  # crude lower bound for the fixed part
    var_tok = sum(counts[i] - overhead for i in counts)
    var_chr = sum(chars[i] for i in counts) or 1
    ratio = var_tok / var_chr
    out = [counts.get(i, overhead + int(chars[i] * ratio)) for i in range(len(records))]
    return out, len(counts), f"count_tokens on {len(counts)} rows, extrapolated to the rest"


def run_estimate(args, records: list[dict], task: Task, quiet: bool = False) -> Estimate:
    price = price_for(args.model, args)
    per_row, counted, method = count_input_tokens(task, args.model, records, args)
    max_tokens = args.max_tokens or task.max_tokens
    est_out = min(args.est_output_tokens or task.est_output_tokens, max_tokens)
    exp_cost = sum(row_cost(t, est_out, price) for t in per_row)
    max_cost = sum(row_cost(t, max_tokens, price) for t in per_row)
    e = Estimate(
        rows=len(records),
        input_tokens=sum(per_row),
        counted_rows=counted,
        method=method,
        expected_output_tokens=est_out * len(records),
        max_output_tokens=max_tokens * len(records),
        expected_cost=exp_cost,
        max_cost=max_cost,
    )
    if not quiet:
        print_estimate(e, args)
    return e


def print_estimate(e: Estimate, args) -> None:
    gate_val = e.max_cost if args.gate == "max" else e.expected_cost
    print(f"model:               {args.model}  (batch pricing, 50% off)")
    print(f"rows:                {e.rows:,}")
    print(f"token method:        {e.method}")
    print(f"input tokens:        {e.input_tokens:,}  (avg {e.input_tokens / e.rows:,.0f}/row)")
    print(f"output tokens:       ~{e.expected_output_tokens:,} expected, {e.max_output_tokens:,} max (max_tokens cap; includes thinking)")
    print(f"projected cost:      ${e.expected_cost:,.4f} expected | ${e.max_cost:,.4f} upper bound")
    verdict = "OK" if gate_val <= args.max_cost else "OVER LIMIT - submit would refuse"
    print(f"gate ({args.gate}):          ${gate_val:,.4f} vs --max-cost ${args.max_cost:,.2f} -> {verdict}")


def cmd_estimate(args) -> int:
    task = load_task(args.task)
    records = read_records(args.input, args.sample)
    e = run_estimate(args, records, task)
    gate_val = e.max_cost if args.gate == "max" else e.expected_cost
    return 0 if gate_val <= args.max_cost else 1


# --------------------------------------------------------------------------- #
# submit
# --------------------------------------------------------------------------- #


def new_manifest(args, task: Task) -> dict:
    return {
        "version": MANIFEST_VERSION,
        "created_at": now_iso(),
        "config": {
            "model": args.model,
            "task_path": args.task,
            "task_fingerprint": task.fingerprint,
            "max_tokens": args.max_tokens or task.max_tokens,
            "input": args.input,
        },
        "rows": {},  # custom_id -> {"id": row id, "chunk": chunk index}
        "chunks": [],  # [{index, status, batch_id, custom_ids, ...}]
    }


def check_config(manifest: dict, args, task: Task) -> None:
    cfg = manifest["config"]
    want = {
        "model": args.model,
        "task_fingerprint": task.fingerprint,
        "max_tokens": args.max_tokens or task.max_tokens,
    }
    diffs = [f"{k}: manifest={cfg.get(k)!r} now={v!r}" for k, v in want.items() if cfg.get(k) != v]
    if diffs:
        die(
            "this out dir's manifest was built with a different config:\n  "
            + "\n  ".join(diffs)
            + "\nUse a fresh --out-dir for a different model/task, or restore the original settings."
        )


def plan_chunks(requests: list[dict], max_requests: int, max_bytes: int) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    cur_bytes = 2  # "[]"
    for r in requests:
        size = len(json.dumps(r, separators=(",", ":")).encode()) + 1
        if size > max_bytes:
            die(f"single request {r['custom_id']} is {size:,} bytes, over the per-batch byte budget")
        if cur and (len(cur) >= max_requests or cur_bytes + size > max_bytes):
            chunks.append(cur)
            cur, cur_bytes = [], 2
        cur.append(r)
        cur_bytes += size
    if cur:
        chunks.append(cur)
    return chunks


def reconcile_submitting(client, chunk: dict) -> str | None:
    """A chunk marked 'submitting' with no batch_id means we crashed (or lost the
    connection) between sending create and recording the id. Look for a batch
    created at/after our intent timestamp with the same request count.
    Returns a batch id if exactly one candidate exists, None if none; dies if ambiguous."""
    intent = dt.datetime.fromisoformat(chunk["intent_at"]) - dt.timedelta(seconds=60)
    n = len(chunk["custom_ids"])
    cands = []
    for b in client.messages.batches.list(limit=100):
        created = b.created_at if isinstance(b.created_at, dt.datetime) else dt.datetime.fromisoformat(str(b.created_at))
        if created < intent:
            break  # list is newest-first
        rc = b.request_counts
        total = rc.processing + rc.succeeded + rc.errored + rc.canceled + rc.expired
        if total == n:
            cands.append(b.id)
    if len(cands) == 1:
        return cands[0]
    if not cands:
        return None
    die(
        f"chunk {chunk['index']} was interrupted mid-submit and {len(cands)} batches could match "
        f"({', '.join(cands)}). Inspect them, then set this chunk's batch_id in the manifest by hand."
    )
    return None


def cmd_submit(args) -> int:
    task = load_task(args.task)
    records = read_records(args.input, args.sample)
    max_tokens = args.max_tokens or task.max_tokens

    manifest = load_manifest(args.out_dir)
    if manifest is None:
        manifest = new_manifest(args, task)
    else:
        check_config(manifest, args, task)

    # Map rows -> custom_ids, detect collisions.
    cid_to_rec: dict[str, dict] = {}
    for r in records:
        cid = custom_id_for(str(r["id"]))
        if cid in cid_to_rec:
            die(f"custom_id collision for ids {cid_to_rec[cid]['id']!r} and {r['id']!r}")
        prev = manifest["rows"].get(cid)
        if prev and prev["id"] != str(r["id"]):
            die(f"custom_id {cid} already maps to row {prev['id']!r} in the manifest")
        cid_to_rec[cid] = r

    # Cost gate on what would actually be sent (rows not yet assigned to a chunk).
    pending = [cid for cid in cid_to_rec if cid not in manifest["rows"]]
    unfinished = [c for c in manifest["chunks"] if c["status"] in ("planned", "submitting")]
    if not pending and not unfinished:
        print(f"nothing to submit: all {len(cid_to_rec)} selected rows are already in submitted batches.")
        return 0

    client = make_client()

    if pending:
        print(f"{len(pending):,} new rows to submit ({len(cid_to_rec) - len(pending):,} already in the manifest).")
        e = run_estimate(args, [cid_to_rec[c] for c in pending], task)
        gate_val = e.max_cost if args.gate == "max" else e.expected_cost
        if gate_val > args.max_cost:
            die(f"projected cost ${gate_val:,.4f} ({args.gate}) exceeds --max-cost ${args.max_cost:,.2f}; refusing to submit", 1)
        if args.dry_run:
            print("--dry-run: stopping before submission.")
            return 0

        reqs = [{"custom_id": c, "params": build_params(task, args.model, cid_to_rec[c], max_tokens)} for c in pending]
        planned = plan_chunks(reqs, args.max_requests, args.max_bytes)
        base = len(manifest["chunks"])
        # Record the plan first: rows are claimed by a chunk before anything is sent.
        for k, chunk_reqs in enumerate(planned):
            idx = base + k
            cids = [r["custom_id"] for r in chunk_reqs]
            manifest["chunks"].append(
                {"index": idx, "status": "planned", "batch_id": None, "custom_ids": cids, "planned_at": now_iso()}
            )
            for c in cids:
                manifest["rows"][c] = {"id": str(cid_to_rec[c]["id"]), "chunk": idx}
        save_manifest(args.out_dir, manifest)
        print(f"planned {len(planned)} chunk(s); manifest written to {manifest_path(args.out_dir)}")
    elif args.dry_run:
        print("--dry-run: unfinished chunks exist but nothing will be sent.")
        return 0

    # Submit every chunk that has no batch id yet (new ones, or ones left over from a crash).
    no_retry = client.with_options(max_retries=0)  # create is not idempotent: never auto-retry it
    import anthropic

    for chunk in manifest["chunks"]:
        if chunk["status"] not in ("planned", "submitting"):
            continue
        if chunk["status"] == "submitting":
            found = reconcile_submitting(client, chunk)
            if found:
                chunk.update(status="submitted", batch_id=found, submitted_at=now_iso(), reconciled=True)
                save_manifest(args.out_dir, manifest)
                print(f"chunk {chunk['index']}: recovered batch {found} from an interrupted submit")
                continue
            print(f"chunk {chunk['index']}: interrupted submit left no batch; resubmitting")

        # Rebuild requests for this chunk from the current input (deterministic).
        missing = [c for c in chunk["custom_ids"] if c not in cid_to_rec]
        if missing:
            die(
                f"chunk {chunk['index']} needs {len(missing)} rows not in the current selection "
                f"(e.g. {missing[0]}); rerun with the same --input/--sample that planned it"
            )
        reqs = [{"custom_id": c, "params": build_params(task, args.model, cid_to_rec[c], max_tokens)} for c in chunk["custom_ids"]]

        chunk.update(status="submitting", intent_at=now_iso())
        save_manifest(args.out_dir, manifest)
        try:
            batch = no_retry.messages.batches.create(requests=reqs)
        except anthropic.APIStatusError as e:
            # The server answered with an error, so no batch was created: safe to retry later.
            chunk["status"] = "planned"
            chunk["last_error"] = f"{e.status_code}: {e.message}"
            save_manifest(args.out_dir, manifest)
            die(f"chunk {chunk['index']}: create failed ({e.status_code}): {e.message}. Rerun submit to retry.", 1)
        except anthropic.APIConnectionError as e:
            # Ambiguous: the batch may or may not exist. Leave 'submitting' for reconcile.
            die(f"chunk {chunk['index']}: connection problem during create ({e}). Rerun submit; it will reconcile first.", 1)
        chunk.update(status="submitted", batch_id=batch.id, submitted_at=now_iso(), processing_status=batch.processing_status)
        save_manifest(args.out_dir, manifest)
        print(f"chunk {chunk['index']}: submitted {len(reqs):,} requests as {batch.id}")
    return 0


# --------------------------------------------------------------------------- #
# poll
# --------------------------------------------------------------------------- #


def require_manifest(out_dir: str) -> dict:
    m = load_manifest(out_dir)
    if m is None:
        die(f"no manifest at {manifest_path(out_dir)}; run submit first")
    return m


def refresh(client, manifest: dict) -> list[dict]:
    rows = []
    for chunk in manifest["chunks"]:
        if not chunk.get("batch_id"):
            rows.append({"chunk": chunk["index"], "batch_id": "-", "status": chunk["status"]})
            continue
        b = client.messages.batches.retrieve(chunk["batch_id"])
        rc = b.request_counts
        chunk["processing_status"] = b.processing_status
        chunk["request_counts"] = rc.model_dump()
        if b.ended_at:
            chunk["ended_at"] = b.ended_at.isoformat() if hasattr(b.ended_at, "isoformat") else str(b.ended_at)
        chunk["expires_at"] = b.expires_at.isoformat() if hasattr(b.expires_at, "isoformat") else str(b.expires_at)
        rows.append({"chunk": chunk["index"], "batch_id": b.id, "status": b.processing_status, **rc.model_dump()})
    return rows


def cmd_poll(args) -> int:
    manifest = require_manifest(args.out_dir)
    client = make_client()
    while True:
        rows = refresh(client, manifest)
        save_manifest(args.out_dir, manifest)
        print(f"[{now_iso()}]")
        print(f"{'chunk':>5}  {'batch_id':<34} {'status':<11} {'proc':>7} {'ok':>7} {'err':>6} {'cancel':>6} {'expired':>7}")
        for r in rows:
            print(
                f"{r['chunk']:>5}  {r['batch_id']:<34} {r['status']:<11} {r.get('processing', ''):>7} "
                f"{r.get('succeeded', ''):>7} {r.get('errored', ''):>6} {r.get('canceled', ''):>6} {r.get('expired', ''):>7}"
            )
        all_ended = all(r["status"] == "ended" for r in rows)
        if all_ended:
            print("all batches ended; run `collect`.")
            return 0
        if not args.wait:
            return 3  # not finished yet
        time.sleep(args.interval)


# --------------------------------------------------------------------------- #
# collect
# --------------------------------------------------------------------------- #


def extract_output(message, validator) -> tuple[dict | None, str | None, str | None]:
    """Returns (parsed_json, reason, detail). reason is None on success."""
    stop = message.stop_reason
    if stop == "refusal":
        cat = getattr(getattr(message, "stop_details", None), "category", None)
        return None, "refusal", f"category={cat}"
    if stop == "max_tokens":
        return None, "invalid", "hit max_tokens (output truncated); raise max_tokens or lower effort"
    text = next((b.text for b in message.content if b.type == "text"), None)
    if text is None:
        return None, "invalid", f"no text block (stop_reason={stop})"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return None, "invalid", f"JSON parse error: {e}"
    errs = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
    if errs:
        return None, "invalid", "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errs[:3])
    return data, None, None


def cmd_collect(args) -> int:
    from jsonschema import Draft202012Validator
    import anthropic

    manifest = require_manifest(args.out_dir)
    task = load_task(manifest["config"]["task_path"] if not args.task_given else args.task)
    if task.fingerprint != manifest["config"]["task_fingerprint"]:
        die("task file changed since submit; validation would use a different schema")
    validator = Draft202012Validator(task.schema)

    input_path = args.input if args.input_given else manifest["config"]["input"]
    want_ids = {v["id"] for v in manifest["rows"].values()}
    by_id: dict[str, dict] = {}
    with open(input_path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                rec.pop(REQUEUE_KEY, None)
                if str(rec.get("id")) in want_ids:
                    by_id[str(rec["id"])] = rec
    missing_inputs = want_ids - by_id.keys()
    if missing_inputs:
        die(f"{len(missing_inputs)} manifest rows not found in {input_path} (e.g. {next(iter(missing_inputs))!r})")

    client = make_client()
    refresh(client, manifest)
    save_manifest(args.out_dir, manifest)

    out = Path(args.out_dir)
    res_tmp, rq_tmp = out / "results.jsonl.tmp", out / "requeue.jsonl.tmp"
    stats = {"succeeded": 0, "invalid": 0, "refusal": 0, "errored": 0, "canceled": 0, "expired": 0, "missing": 0}
    usage = {"input_tokens": 0, "output_tokens": 0}
    pending_chunks = []

    with res_tmp.open("w") as res_f, rq_tmp.open("w") as rq_f:

        def requeue(cid: str, reason: str, detail: str | None, batch_id: str | None) -> None:
            stats[reason] += 1
            rec = dict(by_id[manifest["rows"][cid]["id"]])
            rec[REQUEUE_KEY] = {"reason": reason, "detail": detail, "custom_id": cid, "batch_id": batch_id}
            rq_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        for chunk in manifest["chunks"]:
            bid = chunk.get("batch_id")
            if not bid or chunk.get("processing_status") != "ended":
                pending_chunks.append(chunk["index"])
                continue
            expected = set(chunk["custom_ids"])
            seen: set[str] = set()
            try:
                for item in client.messages.batches.results(bid):  # streamed (JSONL), not loaded whole
                    cid = item.custom_id
                    if cid not in expected or cid in seen:
                        print(f"warning: unexpected/duplicate custom_id {cid} in {bid}", file=sys.stderr)
                        continue
                    seen.add(cid)
                    r = item.result
                    if r.type == "succeeded":
                        data, reason, detail = extract_output(r.message, validator)
                        u = r.message.usage
                        usage["input_tokens"] += u.input_tokens
                        usage["output_tokens"] += u.output_tokens
                        if reason:
                            requeue(cid, reason, detail, bid)
                            continue
                        stats["succeeded"] += 1
                        row = by_id[manifest["rows"][cid]["id"]]
                        res_f.write(
                            json.dumps(
                                {
                                    **row,
                                    "custom_id": cid,
                                    "output": data,
                                    "model": r.message.model,
                                    "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens},
                                    "batch_id": bid,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    elif r.type == "errored":
                        err = r.error.error
                        requeue(cid, "errored", f"{err.type}: {err.message}", bid)
                    elif r.type == "canceled":
                        requeue(cid, "canceled", None, bid)
                    elif r.type == "expired":
                        requeue(cid, "expired", None, bid)
            except anthropic.APIStatusError as e:
                print(f"warning: could not stream results for {bid} ({e.status_code}: {e.message})", file=sys.stderr)
            for cid in sorted(expected - seen):
                requeue(cid, "missing", "no result returned (results unavailable or stream failed)", bid)

    os.replace(res_tmp, out / "results.jsonl")
    os.replace(rq_tmp, out / "requeue.jsonl")
    print(f"results -> {out / 'results.jsonl'}   requeue -> {out / 'requeue.jsonl'}")
    for k, v in stats.items():
        print(f"  {k:<10} {v:,}")
    print(f"  billed usage: {usage['input_tokens']:,} input / {usage['output_tokens']:,} output tokens")
    if pending_chunks:
        print(f"note: chunk(s) {pending_chunks} have not ended; their rows are neither in results nor requeue yet. Rerun collect later.")
        return 3
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--input", default=DEFAULT_INPUT, help=f"input JSONL (default {DEFAULT_INPUT})")
    common.add_argument("--task", default=DEFAULT_TASK, help=f"task config JSON (default {DEFAULT_TASK})")
    common.add_argument("--model", default=DEFAULT_MODEL, help=f"model id (default {DEFAULT_MODEL})")
    common.add_argument("--out-dir", default=DEFAULT_OUT, help=f"manifest/results directory (default {DEFAULT_OUT})")

    cost = argparse.ArgumentParser(add_help=False)
    cost.add_argument("--sample", type=int, default=None, metavar="N", help="use only the first N rows")
    cost.add_argument("--max-cost", type=float, default=10.0, help="refuse to submit above this USD amount (default 10)")
    cost.add_argument("--gate", choices=["max", "expected"], default="max",
                      help="which projection --max-cost is checked against (default: max = every row hits max_tokens)")
    cost.add_argument("--max-tokens", type=int, default=None, help="override the task's max_tokens per request")
    cost.add_argument("--est-output-tokens", type=int, default=None, help="override the task's expected output tokens/row")
    cost.add_argument("--input-price", type=float, default=None, help="batch $/MTok input (for models without a built-in price)")
    cost.add_argument("--output-price", type=float, default=None, help="batch $/MTok output")
    cost.add_argument("--offline", action="store_true", help="approximate tokens locally; makes no API calls")
    cost.add_argument("--max-count-calls", type=int, default=2000,
                      help="count_tokens calls at most; rows beyond are extrapolated (default 2000)")
    cost.add_argument("--workers", type=int, default=8, help="parallel count_tokens calls (default 8)")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("estimate", parents=[common, cost], help="count tokens and project cost; sends nothing")

    s = sub.add_parser("submit", parents=[common, cost], help="chunk and submit batches (rerun-safe)")
    s.add_argument("--max-requests", type=int, default=10_000,
                   help=f"requests per batch (default 10000, API max {API_MAX_REQUESTS_PER_BATCH})")
    s.add_argument("--max-bytes", type=int, default=200 * 1024 * 1024,
                   help="serialized bytes per batch (default 200 MiB, API max 256 MB)")
    s.add_argument("--dry-run", action="store_true", help="estimate and gate, then stop before planning/sending")

    p = sub.add_parser("poll", parents=[common], help="show batch status")
    p.add_argument("--wait", action="store_true", help="keep polling until every batch has ended")
    p.add_argument("--interval", type=int, default=60, help="seconds between polls with --wait (default 60)")

    sub.add_parser("collect", parents=[common], help="stream results, validate, write results + requeue")

    args = ap.parse_args(argv)
    raw = sys.argv[1:] if argv is None else argv
    args.task_given = any(a == "--task" or a.startswith("--task=") for a in raw)
    args.input_given = any(a == "--input" or a.startswith("--input=") for a in raw)

    if args.cmd == "submit":
        if not 1 <= args.max_requests <= API_MAX_REQUESTS_PER_BATCH:
            die(f"--max-requests must be 1..{API_MAX_REQUESTS_PER_BATCH}")
        if not 1 <= args.max_bytes <= API_MAX_BYTES_PER_BATCH:
            die(f"--max-bytes must be 1..{API_MAX_BYTES_PER_BATCH}")
        if args.offline:
            die("--offline is for estimate only; submit gates on real token counts")
    if getattr(args, "sample", None) is not None and args.sample < 1:
        die("--sample must be >= 1")

    return {"estimate": cmd_estimate, "submit": cmd_submit, "poll": cmd_poll, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
