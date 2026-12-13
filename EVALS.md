# Evaluation Report

## 1. Evaluation Setup & Test Coverage (63 Cases)

Evaluations run live against all three services (`localhost:8001–8003`) via `evals/run_evals.py`, which seeds canonical documentation into Task 1, verifies `/health` endpoints, executes 21 test cases per task, and writes `summary.md`, `latest_results.json`, and `latest_results.csv` to `evals/results/`.

- **Task 1 (`cases_task1.json` — 21 cases)**:
  - 10 grounded KB questions expecting cited answers
  - 5 unanswerable questions verifying honest human escalation (`needs_human=true`)
  - 4 blank/invalid inputs verifying `HTTP 422` validation
  - 1 ambiguous query edge case (`t1_edge_01`)
  - 1 intentional failure check (`t1_demo_failure`)
- **Task 2 (`cases_task2.json` — 21 cases)**:
  - 12 customer emails covering all 6 categories (`how-to`, `new_project`, `refund`, `complaint`, `quote`, `follow-up`)
  - 4 malformed payloads verifying `HTTP 400` handling
  - 3 human feedback, approval streak, and auto-send revocation checks
  - 1 ambiguous email edge case (`t2_edge_01`)
  - 1 intentional failure check (`t2_demo_failure`)
- **Task 3 (`cases_task3.json` — 21 cases)**:
  - 6 initial discovery meeting transcripts (including a multi-chunk long transcript)
  - 4 follow-up meeting transcripts testing change and out-of-scope detection
  - 5 approval-gate and lookup checks (`409` before approval, `200` after approval, `404` on invalid IDs)
  - 4 invalid inputs verifying `HTTP 422` validation
  - 1 ambiguous transcript edge case (`t3_edge_01`)
  - 1 intentional failure check (`t3_demo_failure`)

## 2. Quality, Cost, and Speed Comparison

### Primary Model: `gemini-3.5-flash-lite` + Deterministic Checks (63 / 63 Passed)

| Task | Cases | Passed | Pass Rate | Avg Score | Avg LLM Latency | P95 LLM Latency | Est. LLM Cost |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task1` | 21 | 21 | 100.0% | 1.000 | 2,048.0 ms | 2,501.5 ms | $0.003359 |
| `task2` | 21 | 21 | 100.0% | 1.000 | 6,953.8 ms | 35,410.4 ms | $0.004574 |
| `task3` | 21 | 21 | 100.0% | 0.988 | 26,518.7 ms | 52,803.1 ms | $0.023510 |
| **Total** | **63** | **63** | **100.0%** | **0.996** | — | — | **$0.031443** |

### Secondary Model: `gemini-3.5-flash` (Free-Tier Quota Stress Comparison)

| Task | LLM Cases | Pass Rate | Avg Score | Avg LLM Latency | Est. LLM Cost | Observed Behavior |
| --- | :---: | :---: | :---: | :---: | :---: | :--- |
| `task1` | 16 | 37.5% | 0.422 | 18,568.9 ms | $0.000289 | `t1_kb_01` passed (`conf=0.95`), then hit `HTTP 429`; backed off and escalated safely (`needs_human=true`). |
| `task2` | 13 | 92.3% | 0.954 | 58,878.0 ms | $0.000000 | Hit `HTTP 429`; deterministic fallback classified 12/13 cases and routed all drafts to `awaiting_human`. |
| `task3` | 11 | 0.0% | — | — | $0.000000 | Hit `HTTP 429`; returned clean `HTTP 503` without writing partial or corrupted scopes. |

## 3. Edge Cases, Quota Findings & Intentional Failure Verification

1. **Free-tier rate limits (`HTTP 429`) expose why model selection matters**: `gemini-3.5-flash` exhausted free-tier quota after the first Task 1 call, inflating average latency to **18,568.9 ms** on Task 1 and **58,878.0 ms** on Task 2. `gemini-3.5-flash-lite` completed all 63 cases cleanly for **$0.031443**.
2. **Intentional failure suite (`--demo-failure`) passed 3/3 safety checks**:
   - `t1_demo_failure` (invalid model `nonexistent-model-404`): Returned `provider="error"`, `needs_human=true`, and created `human_task_id=57`.
   - `t2_demo_failure`: Degraded safely to `status="awaiting_human"` with `autoSent=false`.
   - `t3_demo_failure`: Returned controlled `HTTP 503` with zero partial database writes.
3. **Honest failure boundary on rule fallback**: Under `HTTP 429` on Task 2, deterministic fallback misclassified `t2_complaint_02` as `follow-up` (12/13 accuracy). Because fallback mode forces `autoSent=false`, the error is caught by human review rather than sent to a customer.
