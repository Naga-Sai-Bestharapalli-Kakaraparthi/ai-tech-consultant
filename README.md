# AI Tech Consultant

An AI Tech Consultant system built across three connected services. It turns any software or service business's help center, customer inbox, and client meeting transcripts into grounded answers, drafted replies, and approved scopes of work.

## Why It Exists

Writing code is no longer the bottleneck for small software teams. Answering repetitive product questions, triaging client emails, and scoping messy discovery calls still take hours of manual senior work. This system automates the repetitive steps while keeping humans in control of risky decisions.

## Architecture

- **Task 1 — Knowledge Brain (`task1-knowledge-brain/`, port `8001`)**: Indexes help-center articles and screenshot context into SQLite + FTS5. Answers questions with source citations and routes unknown or low-confidence queries to a human queue (`needs_human=true`).
- **Task 2 — Inbox Agent (`task2-inbox-agent/`, port `8002`)**: Classifies customer emails (`how-to`, `new_project`, `refund`, `complaint`, `quote`, `follow-up`), queries Task 1 over HTTP for product facts, drafts replies, tracks unedited human approval streaks, and routes ambiguous or failed requests to `awaiting_human` (`autoSent=false`).
- **Task 3 — Meeting to Scope (`task3-meeting-to-scope/`, port `8003`)**: Chunks long meeting transcripts into tasks and hour estimates, queries Task 1 for existing product settings before estimating custom code, flags scope changes on follow-up calls, and enforces human approval before export.

## Setup & One-Command Run

1. Open Git Bash in `/c/business_labs_project` with your Python `.venv` and `.env` configured.
2. Start all three services with one command:

```bash
cd /c/business_labs_project
./start.sh
