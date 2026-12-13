# System Design: AI Tech Consultant

## 1. The Problem in My Own Words

Client software projects have dropped sharply in price because AI tools speed up coding. To stay profitable, a small software or service company must handle 10x more client inquiries without hiring 10x more consultants.

The real bottleneck sits outside writing code:
1. **Product knowledge is scattered**: Answers live across hundreds of help-center pages and screenshots that change daily.
2. **Inbox triage is slow and risky**: Slow replies lose leads, while wrong replies on refunds, quotes, or complaints lose trust.
3. **Client meetings cause scope creep**: Clients describe problems loosely, developers need exact tasks, and follow-up calls quietly add unquoted work.

I designed this system to be company-agnostic. Any software or service business can plug in its own help center or knowledge base, email stream, and meeting transcripts without rewriting the service architecture.

## 2. Features I Chose and Why

- **Strict API-only handoffs between tasks**: Tasks 2 (`task1Client.ts`) and 3 (`task1_client.py`) call Task 1 over HTTP rather than importing or copying its code. This keeps language boundaries clean (`Python` for Tasks 1 & 3, strict `TypeScript` for Task 2) and lets each service fail independently.
- **SQLite + FTS5 local retrieval with explicit escalation (`needs_human=true`)**: Local full-text indexing gives sub-second retrieval with zero paid cloud dependencies. When confidence is low or an article is missing, Task 1 escalates to a human queue instead of guessing.
- **Approval streak tracking with safe default (`awaiting_human`, `autoSent=false`)**: Trust in automated email replies must be earned. Task 2 tracks consecutive unedited human approvals per email category and holds any ambiguous, low-confidence, or failed call for human review.
- **Knowledge-checked scoping + follow-up change detection**: Task 3 queries Task 1 before estimating custom engineering hours so existing product settings are used first. On follow-up calls, it separates unchanged items, modified items, and net-new out-of-scope requests.
- **Hard approval gate before scope export**: Unapproved scopes return `HTTP 409` on export and only unlock (`HTTP 200`) after explicit human sign-off.

## 3. Features I Dropped and Why

- **Paid cloud hosting and managed vector databases**: Dropped so the entire project runs locally on Windows using VS Code, Git Bash, Python `.venv`, and Node.js with zero recurring infrastructure cost.
- **Unattended auto-sending on first pass**: Dropped because one hallucinated refund policy or misquoted timeline costs more than reviewing drafts manually.
- **Complex multi-page front-end dashboards**: Dropped in favor of clean API endpoints, structured JSON outputs, and automated evaluation reports so engineering effort stayed focused on accuracy, reliability, and clear failure handling.

## 4. How the Three Tasks Connect

```text
+-------------------------------------------------------------------+
|               Caller / Evaluator / Demo Runner                    |
+-------------------------------------------------------------------+
         |                        |                        |
         v                        v                        v
+-----------------+      +-----------------+      +-----------------+
| Task 1 (:8001)  |      | Task 2 (:8002)  |      | Task 3 (:8003)  |
| Knowledge Brain |      | Inbox Agent     |      | Meeting->Scope  |
| - Python/SQLite |      | - TypeScript    |      | - Python        |
| - FTS5 + cites  |      | - 6-way triage  |      | - Chunking      |
| - Human queue   |      | - Draft + streak|      | - Scope delta   |
+-----------------+      +-----------------+      +-----------------+
         ^                        |                        |
         +------- HTTP API Fact Lookup (No Code Copy) -----+
