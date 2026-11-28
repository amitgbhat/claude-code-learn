# batch_infer

Runs one prompt over every row of a JSONL dataset using Anthropic's [Message Batches API](https://platform.claude.com/docs/en/build-with-claude/batch-processing). Batch requests cost 50% of the normal price. Most batches finish within an hour, and every batch finishes or expires within 24 hours.

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## Input and task

- **Input:** `data/input.jsonl`, one JSON object per line. Each object must have a unique `id` and a `text` field. Any other fields are kept and copied into the results.
- **Task:** `tasks/classify.json` sets the system prompt, the user template (`{field}` placeholders are filled from each record), the output JSON Schema, `max_tokens`, `effort` and the expected output tokens per row. The output schema is enforced with structured outputs (`output_config.format`) and checked again with `jsonschema` when results are collected. The bundled task is an example (support-ticket triage: category, sentiment and summary). Replace it with your own labels or fields, or pass `--task path/to/other.json`.
- **Model:** `--model` (default `claude-haiku-5-5`).

`data/input.example.jsonl` holds 120 synthetic rows for trying the tool out.

## Workflow

```bash
# 1. Project the cost. Only count_tokens is called (it is free); nothing is sent for inference.
python3 batch_infer.py estimate --sample 100

# 2. Submit. This repeats the estimate and refuses if it exceeds --max-cost (default $10).
python3 batch_infer.py submit --sample 100

# 3. Check progress, or wait until every batch has ended.
python3 batch_infer.py poll --wait

# 4. Download the results.
python3 batch_infer.py collect
```

Once the 100-row sample looks right, run `submit` again without `--sample`. Only the rows that aren't in the manifest yet are submitted.

### estimate
- Counts input tokens with `messages.count_tokens`, including the system prompt and the output schema. Above `--max-count-calls` rows (default 2000), it counts an even spread of rows and extrapolates the rest.
- Prints two costs:
  - **expected:** every row uses `est_output_tokens`.
  - **upper bound:** every row uses all of `max_tokens`. Thinking counts as output tokens.
- `--max-cost` is checked against the upper bound by default. Pass `--gate expected` to check the expected cost instead.
- `--offline` estimates tokens from character counts (about 3.5 characters per token) and needs no API key. Treat these numbers as rough.
- Prices are built in for current models. For any other model, pass `--input-price` and `--output-price` (batch price in $/MTok).

### submit
- Splits rows into batches of up to `--max-requests` (default 10,000) requests and `--max-bytes` (default 200 MiB). The API limits are 100,000 requests and 256 MB per batch.
- `custom_id` is the row `id` when that id is legal for the API (`^[a-zA-Z0-9_-]{1,64}$`). Otherwise it is a stable hash of the id.
- **Reruns don't submit anything twice.** `out/manifest.json` is written atomically at each step:
  1. Rows are assigned to a chunk and the plan is saved.
  2. The chunk is marked `submitting` with a timestamp.
  3. `batches.create` is called with SDK retries turned off, because creating a batch is not idempotent.
  4. The `batch_id` is recorded and the chunk is marked `submitted`.
- A chunk that already has a `batch_id` is never sent again.
- If a run crashes or loses its connection between steps 3 and 4, the next `submit` looks for a batch created after the timestamp with the same request count:
  - One match: it records that batch and doesn't submit again.
  - No match: it submits the chunk again.
  - More than one match: it stops and asks you to set the `batch_id` in the manifest yourself.
- An out directory belongs to one model, task and `max_tokens` setting. If any of these change, `submit` refuses. Use a new `--out-dir` for a different setup.
- `--dry-run` runs the estimate and the cost check, then stops.

### poll
Prints the status and request counts of each batch and saves them to the manifest. Exits with 0 when every batch has ended and 3 while any are still running. `--wait --interval 60` keeps polling until all have ended.

### collect
- Streams each finished batch's results and matches them to input rows by `custom_id`. The API returns results in no particular order.
- Writes `out/results.jsonl`: each line is the original record plus `output` (the parsed JSON), `usage`, `model` and `batch_id`.
- Writes `out/requeue.jsonl`: the original record plus `_requeue: {reason, detail, custom_id, batch_id}` for every row that didn't produce a valid result. Reasons:
  - `errored`, `expired` or `canceled` (from the API)
  - `refusal`
  - `invalid`: bad JSON, a schema violation, or output cut off at `max_tokens`
  - `missing`: no result came back
- Batches that haven't ended are skipped. Run `collect` again later. It rewrites both files on every run.
- To retry the failed rows, use the requeue file as input in a new out directory. The `_requeue` field is ignored when the file is read.
  ```bash
  python3 batch_infer.py submit --input out/requeue.jsonl --out-dir out/retry1
  ```

## Notes
- Results can be downloaded for 29 days after a batch is created.
- The API checks each request's parameters only after the whole batch has run, so a malformed request shows up as `errored` rows in `collect`, not as an error from `submit`. Submitting a small `--sample` first catches this early.
- `claude-haiku-5-5` uses adaptive thinking by default. The task sets `effort: low` to keep thinking short on a simple classification task. Raise it if quality isn't good enough.
- `python3 -m unittest discover -s tests` runs offline tests against a fake client. They cover chunking, rerun safety, crash recovery, the cost check, and the collect/requeue logic.
