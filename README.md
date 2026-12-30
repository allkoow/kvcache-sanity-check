# kvcache-sanity-check

Most LLM benchmarks measure throughput and time-to-first-token — they send a prompt in and check that *something* came back quickly. That means a server can score well while returning garbage. This tool checks that your inference server is returning **correct** answers, not just fast ones.

The primary target is [LMCache](https://github.com/LMCache/LMCache) with segmented prefill: when some KV cache blocks are missing and must be recomputed, this tool verifies the recomputation happened correctly and the model's answers are still accurate.

## How it works

Each test scenario loads several documents into the model's context through a multi-turn conversation, then asks a question that requires recalling a specific document. Scenarios are designed so the question targets a document whose answer is unambiguous — answering from the wrong document is obvious.

For each scenario, the tool generates one UUID shared by the reference call and all target iterations. The reference call runs **first**, giving the server a clean full recompute that both establishes the ground truth answer and warms the KV cache. Every subsequent target iteration reuses the same UUID, so it hits the blocks cached by the reference call — which LMCache may have offloaded to CPU/disk in the meantime.

```
┌──────────────────────────────────────────────────────────────────┐
│  Reference call  (UUID X)  →  answer  (clean recompute, warms cache) │
│                                                                  │
│  Target iter 1   (UUID X)  →  answer  (from cache)              │
│  Target iter 2   (UUID X)  →  answer  (from cache)              │
│  Target iter N   (UUID X)  →  answer  (from cache)              │
│                                                                  │
│  Judge call (fresh UUID)  →  score + pass/fail per iter          │
└──────────────────────────────────────────────────────────────────┘
```

Every target iteration exercises the cache equally — there is no cold-start iteration. A divergence between any target answer and the reference is a KV cache correctness bug.

## Installation

```bash
pip install -e .
```

Requires Python 3.10+.

## Quick start

```bash
# Copy and edit the sample config
cp kvcache-check.yaml.example kvcache-check.yaml
$EDITOR kvcache-check.yaml   # set target_url and model

# Run
kvcache-check
```

## Usage

```bash
# Minimal — point at a running vLLM/LMCache server
kvcache-check --target-url http://localhost:8000 --model meta-llama/Llama-3.1-8B-Instruct

# Run each scenario 5 times to catch intermittent failures
kvcache-check --target-url http://localhost:8000 --model <model> --iterations 5

# Tighter pass threshold (default is 0.7)
kvcache-check --target-url http://localhost:8000 --model <model> --threshold 0.85

# Only catch wrong-document answers (less sensitive, good for initial testing)
kvcache-check --target-url http://localhost:8000 --model <model> --judge-prompt topic

# Use a separate, stronger model as judge
kvcache-check \
  --target-url http://localhost:8000 --model <model> \
  --judge-url https://api.openai.com --judge-model gpt-4o-mini --judge-api-key sk-...

# Save full run traces for later review
kvcache-check --target-url http://localhost:8000 --model <model> --log-file runs.jsonl

# Write a CloudAI-compatible accuracy summary (Task,Correct,Total,Accuracy,... with an
# OVERALL row); written once the run finishes, regardless of the exit code
kvcache-check --target-url http://localhost:8000 --model <model> --accuracy-csv accuracy.csv

# Show both answers for every test, not just failures
kvcache-check --target-url http://localhost:8000 --model <model> --verbose
```

Exits with code 0 if all scenarios pass, 1 if any fail — suitable for CI.

A config file is auto-discovered at `./kvcache-check.yaml` or `~/.config/kvcache-check/config.yaml`. All CLI flags can be set there. See `kvcache-check.yaml.example`.

## Replay after a server restart

Use two separate invocations to test the first read after a restart. In the first invocation, save the
reference without sending a replay or calling the judge.

```bash
kvcache-check --target-url http://localhost:8000 --model openai/gpt-oss-20b \
  --scenarios-file scenarios.yaml --plan reference --reference-retries 0 --temperature 0 \
  --state-dir r1 --accuracy-csv r1/accuracy_results.csv
```

After a successful run, restart the server and replay the saved conversations.

```bash
kvcache-check --target-url http://localhost:8000 --model openai/gpt-oss-20b \
  --reference-set r1/reference_set.json --plan replay --iterations 1 \
  --state-dir r2 --accuracy-csv r2/accuracy_results.csv
```

- R1 requires `--state-dir`. Its CSV reports whether each saved reference is complete. For `exact`
  cases the answer must also contain every key fact. Only R2 measures replay correctness. Use an
  `exact` case when the measurement window must contain a single request and no judge call.
- R2 reads the messages, prefix, key facts, temperature and token budget from the saved file. It checks
  the model and rejects conflicting generation settings. If supplied, scenario and corpus inputs must
  reproduce the saved cases. Keep the saved JSON private if the documents contain sensitive data.
- `--reference-set` allows only `wait` and `replay` steps. Without it, a replay plan still generates
  a reference automatically when the plan has no explicit reference step. Both split modes run only
  multi-turn cases. Sequential pairs require a normal combined run.
- For an orchestrated test, use `--plan wait,reference,wait` and `--plan wait,replay,wait`. Each
  invocation pauses at `control/wait-1.waiting` and `control/wait-2.waiting` in its own state directory.
  Create the corresponding `.continue` or `.abort` file after the marker appears.

## Server metrics of plan steps

A plan step pinned to a worker alias (`reference[:CASE]@ALIAS`, `replay[:CASE]@ALIAS`) can record how the
Prometheus counters of that worker grew during the step. The orchestrating test writes
`<state-dir>/control/metrics_endpoints.json` next to `control/routing.json`, mapping each alias to the
worker's `/metrics` URL or a list of URLs. Use the optional `*` entry for unpinned steps on a single
worker. For example, collect both vLLM and LMCache MP counters on the local node.

```json
{"*": ["http://localhost:9090/metrics", "http://localhost:18080/metrics"]}
```

When the URLs of unpinned steps are known before the run, pass them on the command line instead of the `*`
entry. `--metrics-endpoint` can be repeated and needs `--state-dir`:

```bash
kvcache-check ... --state-dir state \
  --metrics-endpoint http://localhost:9090/metrics --metrics-endpoint http://localhost:18080/metrics
```

The file is read when each reference or replay step starts. Each endpoint is scraped once before the step
and then every 2 s for up to 60 s. The step settles when `lmcache:*` and `lmcache_mp_*` counters have
stayed unchanged for 12 s. The check ignores only `lmcache_mp_l1_eviction_loop_ticks`, which advances
even when the server is idle. The export includes this counter and all other counter families, with
the growth during the step per label set, in `<state-dir>/metrics/<step-name>/server_metrics_export.json`
(`reference-1`, `replay-2`, ... as named by the plan). The file follows the aiperf 0.8
`server_metrics_export.json` layout:

```json
{
  "schema_version": "1.0",
  "summary": {
    "endpoints_configured": ["http://daria04:9090/metrics"],
    "endpoints_successful": ["http://daria04:9090/metrics"],
    "start_time": "2026-12-07T12:00:00+00:00",
    "end_time": "2026-12-07T12:00:30+00:00",
    "worker_alias": "W4",
    "settled": true,
    "errors": []
  },
  "metrics": {
    "lmcache:num_hit_tokens": {
      "type": "counter",
      "series": [
        {"endpoint_url": "http://daria04:9090/metrics", "labels": {"worker_id": "0"}, "stats": {"total": 4096}}
      ]
    }
  }
}
```

- A series missing from the before scrape counts from 0.
- `settled` is false when the counters did not settle in time or the wait was interrupted; the last scrape
  is used.
- A scrape error leaves the step running. It appears in `errors`, excludes that URL from
  `endpoints_successful` and sets `settled` to false.
- Each file holds one worker only: `lmcache:*` series of different hosts carry identical labels (`worker_id`
  is the TP rank).
- Without the endpoints file, or without an entry for the alias, the step runs as usual with a warning and
  writes no metrics. Unpinned steps are only scraped when `*` is configured.

## Reviewing logs with the TUI

Run with `--log-file` to save traces, then browse them interactively:

```bash
kvcache-check --log-file runs.jsonl   # (or set log_file in config)
kvcache-logs runs.jsonl
```

The TUI shows a run list on the left and a detail pane on the right with collapsible sections for the full conversation, target answer, reference answer, and judge exchange.

```
┌─ Runs ──────────┬─ Detail ──────────────────────────────────────┐
│ early_doc_recall│  early_doc_recall  iter 1  PASS 90%            │
│   iter 1  ✓    │  ▼ Conversation                                 │
│   iter 2  ✓    │    system: You are a helpful…                   │
│   iter 3  ✗    │    user:   <History of the Internet…>           │
│ middle_doc      │    …                                            │
│   iter 1  ✓    │  ▼ Target answer                                │
│                 │  ▼ Reference answer                             │
│                 │  ▼ Judge exchange + raw response                │
└─────────────────┴────────────────────────────────────────────────┘
```

Key bindings: `j`/`k` or arrow keys to navigate, `q` to quit.

## Default scenarios

| Scenario | Mode | What it tests |
|---|---|---|
| `early_doc_recall` | multi-turn | Recall the **first** document loaded — tests recomputation of blocks near the attention sinks |
| `middle_doc_recall` | multi-turn | Recall the **third** document loaded — tests recomputation of mid-sequence blocks |
| `specific_fact_retrieval` | multi-turn | Retrieve a specific named entity from an early document — catches value-tensor corruption (correct topic, wrong fact) |
| `sequential_summarize` | sequential pairs | Independent summarize requests in the same chat — tests cross-turn cache contamination |

With stochastic eviction, all blocks have equal probability of being evicted. Early-document scenarios are still valuable because the first tokens of the sequence act as "attention sinks" — they absorb a disproportionate share of attention across all layers — so recomputation errors there have outsized impact on output quality.

The corpus uses full Wikipedia articles (~5,000–15,000 words each) downloaded via `scripts/download_corpus.py`. Topics are distinct enough that answering about the wrong one is unambiguous.

## Context-length presets

`kvcache_sanity/data/scenarios/presets/` has one scenario file per target context window, sized to sit comfortably below that window (not right at the edge) so a run against a server configured for that window doesn't error out on a snug prompt. Each file's header comment shows the token math and the `--max-tokens` value it assumes.

| Preset | Window | Recall target | Recommended flags |
|---|---|---|---|
| `4k` | 4,096 | first (smallest) document | `--max-tokens 256` |
| `8k` | 8,192 | first document | `--max-tokens 512` |
| `32k` | 32,768 | first + middle document | `--max-tokens 1024` (default) |
| `128k` | 131,072 | first document | `--max-tokens 2048` |

```bash
kvcache-check --target-url http://localhost:8000 --model <model> \
  --scenarios 32k --max-tokens 1024
```

`--scenarios NAME` resolves a preset by name against the user scenarios dir first, then the bundled presets, then the bundled `default.yaml` (so `--scenarios default` also works) — this is what makes presets reachable from an installed package, where the bundled files no longer sit at a predictable path relative to your working directory. To point at a scenario file directly instead, use `--scenarios-file path/to/file.yaml` (see below); the two flags are mutually exclusive.

Document token counts are the corpus's rough `chars/4` estimate (see `approximate_tokens` in `corpus.py`), not an exact tokenizer count — that's why each preset leaves ~10–18% headroom rather than targeting the window exactly. If your server's actual tokenizer produces meaningfully more tokens per document than this estimate, trim a document from the list or raise `--max-tokens` down accordingly.

## Judge prompts

| Prompt | Use when |
|---|---|
| `strict` (default) | Fine-grained consistency scoring — catches partial errors and detail drift |
| `topic` | Only fails if the model clearly addressed the wrong document — good for initial testing |

The judge's response is constrained to a JSON schema (`response_format`, which vLLM serves with guided decoding such as xgrammar), so it can't come back as prose or with a bad score. Truncation (`--judge-max-tokens`) can still cut it off, and the retry logic covers that. Pass `--no-judge-structured` for a server that rejects `response_format`.

## Extending

**Download more corpus documents:**
```bash
python scripts/download_corpus.py "Alan Turing" "Byzantine Empire"
python scripts/download_corpus.py --list   # show defaults
```

**Add scenarios/documents without touching the install** — drop `.yaml` scenario files or `.txt` corpus documents into the user data directory and they're merged on top of the bundled ones (a user `id`/`doc_id` that matches a bundled one wins):

```
~/.local/share/kvcache-sanity-check/scenarios/*.yaml
~/.local/share/kvcache-sanity-check/corpus/*.txt
```

This follows the XDG Base Directory spec (`$XDG_DATA_HOME/kvcache-sanity-check` if set), or override the whole location with `KVCACHE_DATA_DIR=/path/to/dir`.

**Full override instead of merge** — pass `--scenarios-file path/to/custom.yaml` or `--corpus-dir /path/to/docs` to use *only* that file/directory, ignoring both the bundled and user data. Documents must be `.txt` with `# Title` on the first line.

Corpus lookup itself isn't affected by which scenario file/preset you pick — `load_documents()` always does its own bundled+user merge (see above) unless you pass `--corpus-dir` explicitly, in which case *only* that directory is searched, even for a `--scenarios NAME` preset that expects a document only present in the bundled or user corpus.

## Roadmap

- [ ] LMCache control API integration — programmatically set eviction/failure rate and sweep quality vs. eviction-rate curves rather than just observing
- [ ] Embedding-based similarity as an alternative to LLM-as-judge
- [ ] Structured JSON output for integration with dashboards / CI reporters
