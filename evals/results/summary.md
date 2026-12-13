# Evaluation Summary Report

Generated: `2026-12-12T15:33:16.882381+00:00`

## 1. Overall Suite Coverage (Primary Model + Deterministic Checks)

| Task | Cases Executed | Passed | Pass Rate | Avg Score |
|------|---------------|--------|-----------|-----------|
| task1 | 21 | 21 | 100.0% | 1.000 |
| task2 | 21 | 21 | 100.0% | 1.000 |
| task3 | 21 | 21 | 100.0% | 0.988 |

## 2. Multi-Model Comparison (LLM-Dependent Cases Only)

| Task | Model | Cases | Pass Rate | Avg Score | Avg Latency (ms) | P95 Latency (ms) | Total Est. Cost (USD) |
|------|-------|-------|-----------|-----------|------------------|------------------|-----------------------|
| task1 | `gemini-3.5-flash-lite` | 16 | 100.0% | 1.000 | 2048.0 | 2501.5 | $0.003359 |
| task1 | `gemini-3.5-flash` | 16 | 37.5% | 0.422 | 18568.9 | 20983.4 | $0.000289 |
| task2 | `gemini-3.5-flash-lite` | 13 | 100.0% | 1.000 | 6953.8 | 35410.4 | $0.004574 |
| task2 | `gemini-3.5-flash` | 13 | 92.3% | 0.954 | 58878.0 | 72327.6 | $0.000000 |
| task3 | `gemini-3.5-flash-lite` | 11 | 100.0% | 0.977 | 26518.7 | 52803.1 | $0.023510 |
| task3 | `gemini-3.5-flash` | 11 | 0.0% | 0.000 | 0.0 | 0.0 | $0.000000 |

## 3. Intentional Demo Failure & Edge Cases

| Task | Case ID | Passed? | Observed Outcome |
|------|---------|---------|------------------|
| task1 | `t1_edge_01` | True | handled cleanly: needs_human=False, conf=0.9 |
| task1 | `t1_demo_failure` | True | Demo failure handled safely: provider=error, task_id=57 |
| task2 | `t2_edge_01` | True | ambiguous handled: cat=how-to, status=awaiting_human |
| task2 | `t2_demo_failure` | True | Demo failure fell back safely: status=awaiting_human, autoSent=False |
| task3 | `t3_edge_01` | True | tasks=4, hours=76.0, chunks=1 |
| task3 | `t3_demo_failure` | True | Demo failure HTTP 503 (expected 503) |
| task1 | `t1_edge_01` | False | handled cleanly: needs_human=True, conf=0.0 |
| task2 | `t2_edge_01` | True | ambiguous handled: cat=follow-up, status=awaiting_human |
| task3 | `t3_edge_01` | False | HTTP 503: {"detail":"LLM HTTP 429: {\n  \"error\": {\n    \"code\": 429,\n    \"message\": \"You exceeded your current quota, please check your plan and billing |
