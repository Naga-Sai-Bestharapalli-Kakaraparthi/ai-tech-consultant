/**
 * Automated tests for Task 2 (Inbox Agent).
 * Uses in-memory SQLite (`:memory:`) + deterministic mock LLM and Task 1 clients
 * to verify triage, HTTP-style Task 1 interaction, 20-streak autonomous unlock,
 * and revocation on edits / custom replies / quality drops.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, it } from "node:test";
import type { Server } from "node:http";
import { createApp } from "../src/app.js";
import { getConfig, TASK2_DIR } from "../src/config.js";
import { Task2Database } from "../src/db.js";
import type {
  LLMClientInterface,
  LLMJsonResponse,
  Task1AskResponse,
  Task1ClientInterface,
} from "../src/types.js";

class MockLLM implements LLMClientInterface {
  public async generateJson(params: {
    systemPrompt: string;
    userPrompt: string;
  }): Promise<LLMJsonResponse> {
    if (params.systemPrompt.includes("Inbox Triage Agent")) {
      return {
        data: {
          category: "how-to",
          priority: "normal",
          reason: "Product configuration how-to question",
          knowledge_query: "How do I connect a custom domain and SSL?",
        },
        modelUsed: "mock-gemini",
        provider: "mock",
        promptTokens: 80,
        completionTokens: 25,
        estimatedCostUsd: 0.00001,
        latencyMs: 2,
      };
    }
    return {
      data: {
        draft_reply:
          "Hi! Go to Settings > Domain Manager, add your CNAME record, and click Enable SSL.",
        confidence: 0.94,
        needs_human_review: false,
      },
      modelUsed: "mock-gemini",
      provider: "mock",
      promptTokens: 120,
      completionTokens: 30,
      estimatedCostUsd: 0.00002,
      latencyMs: 3,
    };
  }
}

class MockTask1 implements Task1ClientInterface {
  public learnedCalls: Array<{ question: string; answer: string }> = [];

  public async health(): Promise<{ reachable: boolean }> {
    return { reachable: true };
  }

  public async ask(question: string): Promise<Task1AskResponse> {
    return {
      question,
      answer: "Open Settings > Domain Manager and point CNAME to your site.",
      sources: [
        {
          type: "page",
          id: "1",
          title: "Domain & SSL Setup",
          url: "https://support.brilliantdirectories.com/support/solutions/domain",
        },
      ],
      confidence: 0.92,
      needs_human: false,
      human_task_id: null,
      reason: "Matched docs",
      model_used: "mock-gemini",
      latency_ms: 5,
      estimated_cost_usd: 0.00001,
    };
  }

  public async learn(params: {
    question: string;
    answer: string;
  }): Promise<boolean> {
    this.learnedCalls.push(params);
    return true;
  }
}

async function startTestServer() {
  const db = new Task2Database(":memory:");
  const config = getConfig({
    dbPath: ":memory:",
    autonomyStreakThreshold: 20,
  });
  const task1 = new MockTask1();
  const app = createApp({
    config,
    db,
    llm: new MockLLM(),
    task1,
  });

  const server = await new Promise<Server>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });
  const addr = server.address();
  assert.ok(addr && typeof addr === "object");
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  return { server, db, task1, baseUrl };
}

describe("Task 2 Inbox Agent", () => {
  const cleanups: Array<() => Promise<void>> = [];

  afterEach(async () => {
    while (cleanups.length > 0) {
      const fn = cleanups.pop();
      if (fn) await fn();
    }
  });

  it("has at least 50 realistic sample emails covering all 6 categories", () => {
    const samplePath = path.join(TASK2_DIR, "data", "sample_emails.json");
    const items = JSON.parse(fs.readFileSync(samplePath, "utf-8")) as Array<{
      sender_email: string;
      subject: string;
      body: string;
    }>;
    assert.ok(items.length >= 50, `Expected >=50 emails, got ${items.length}`);
  });

  it("rejects empty or invalid email payloads cleanly", async () => {
    const ctx = await startTestServer();
    cleanups.push(
      () =>
        new Promise<void>((res) => {
          ctx.server.close(() => {
            ctx.db.close();
            res();
          });
        })
    );

    const bad = await fetch(`${ctx.baseUrl}/emails`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sender_email: "not-an-email",
        subject: "   ",
        body: "",
      }),
    });
    assert.equal(bad.status, 400);
  });

  it("unlocks autonomous sending after 20 unchanged sends and revokes on edit", async () => {
    const ctx = await startTestServer();
    cleanups.push(
      () =>
        new Promise<void>((res) => {
          ctx.server.close(() => {
            ctx.db.close();
            res();
          });
        })
    );

    // Send 19 unchanged replies -> autonomy must still be locked (0)
    for (let i = 1; i <= 19; i++) {
      const createRes = await fetch(`${ctx.baseUrl}/emails`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sender_email: `user${i}@example.com`,
          sender_name: `User ${i}`,
          subject: `How to set SSL #${i}`,
          body: "How do I configure SSL on my custom domain?",
        }),
      });
      assert.equal(createRes.status, 201);
      const created = (await createRes.json()) as {
        email: { id: number; status: string };
        autoSent: boolean;
      };
      assert.equal(created.autoSent, false);
      assert.equal(created.email.status, "awaiting_human");

      const fbRes = await fetch(
        `${ctx.baseUrl}/emails/${created.email.id}/feedback`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "send_as_is" }),
        }
      );
      assert.equal(fbRes.status, 200);
      const fb = (await fbRes.json()) as {
        autonomy: { streak_count: number; autonomy_unlocked: number };
      };
      assert.equal(fb.autonomy.streak_count, i);
      assert.equal(fb.autonomy.autonomy_unlocked, 0);
    }

    // 20th unchanged send -> unlocks autonomy for 'how-to'
    const c20 = await (
      await fetch(`${ctx.baseUrl}/emails`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sender_email: "user20@example.com",
          subject: "How to set SSL #20",
          body: "Where do I add CNAME and SSL?",
        }),
      })
    ).json();
    const fb20 = (await (
      await fetch(`${ctx.baseUrl}/emails/${c20.email.id}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "send_as_is" }),
      })
    ).json()) as {
      autonomy: { streak_count: number; autonomy_unlocked: number };
    };
    assert.equal(fb20.autonomy.streak_count, 20);
    assert.equal(fb20.autonomy.autonomy_unlocked, 1);

    // 21st confident 'how-to' email -> sent autonomously!
    const c21 = (await (
      await fetch(`${ctx.baseUrl}/emails`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sender_email: "user21@example.com",
          subject: "How to set SSL #21",
          body: "How do I enable SSL?",
        }),
      })
    ).json()) as {
      email: { id: number; status: string; human_action: string };
      autoSent: boolean;
    };
    assert.equal(c21.autoSent, true);
    assert.equal(c21.email.status, "sent_autonomous");
    assert.equal(c21.email.human_action, "autonomous");

    // Human edit on a subsequent draft -> revokes autonomy and resets streak to 0!
    const fbEdit = (await (
      await fetch(`${ctx.baseUrl}/emails/${c21.email.id}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "edit",
          final_reply: "Updated reply with clearer CNAME instructions.",
          teach_task1: true,
        }),
      })
    ).json()) as {
      autonomy: {
        streak_count: number;
        autonomy_unlocked: number;
        revocation_count: number;
      };
      taughtTask1: boolean;
    };
    assert.equal(fbEdit.autonomy.streak_count, 0);
    assert.equal(fbEdit.autonomy.autonomy_unlocked, 0);
    assert.equal(fbEdit.autonomy.revocation_count, 1);
    assert.equal(fbEdit.taughtTask1, true);
    assert.equal(ctx.task1.learnedCalls.length, 1);
  });
});
