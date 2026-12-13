# AI Collaboration Log

## 5 Most Useful Prompts

1. **Clean service boundaries & HTTP contracts**: Prompted to structure Tasks 1 (`8001`, Python), 2 (`8002`, TypeScript), and 3 (`8003`, Python) as independent services where Tasks 2 and 3 query Task 1 over HTTP (`task1Client.ts` and `task1_client.py`) rather than sharing internal database code.
2. **Explicit failure & fallback states**: Asked to design deterministic fallback behavior for `HTTP 429` quota errors and invalid model calls (`needs_human=true` on Task 1, `awaiting_human` + `autoSent=false` on Task 2, and clean `HTTP 503` on Task 3).
3. **Follow-up meeting delta & approval gates**: Prompted to compare follow-up meeting transcripts against prior scopes to separate unchanged, modified, and out-of-scope work, enforced by `HTTP 409` before approval and `HTTP 200` after approval.
4. **63-case evaluation harness & `--demo-failure` flag**: Built `evals/run_evals.py` to test 21 cases per task (grounded, unanswerable, invalid payloads, edge cases, and failure demos) and log pass rate, latency, P95, and cost.
5. **Company-agnostic framing**: Refined inputs, schemas, and documentation so any software or service business can plug in its own help center, inbox, and meeting transcripts.

## 1 Time I Rejected the AI's Suggestion and Why

- **What the AI suggested**: Letting Task 2 auto-send replies immediately whenever model confidence looked high or when deterministic keyword rules matched a category.
- **Why I rejected it**: A single wrong reply on a refund, quote, or complaint damages client trust immediately. Keeping `autoSent=false` by default on fallback/ambiguity and requiring a tracked streak of unedited human approvals makes automation auditable and safe.
