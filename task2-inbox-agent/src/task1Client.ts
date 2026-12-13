/**
 * HTTP-only client for communicating with Task 1 (Knowledge Brain on :8001).
 * Never imports Task 1 code or touches Task 1's SQLite file.
 */

import type { Task1AskResponse, Task1ClientInterface } from "./types.js";

export class HttpTask1Client implements Task1ClientInterface {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;

  constructor(baseUrl: string, timeoutMs = 25_000) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.timeoutMs = timeoutMs;
  }

  public async health(): Promise<{ reachable: boolean; detail?: unknown }> {
    try {
      const res = await fetch(`${this.baseUrl}/health`, {
        signal: AbortSignal.timeout(4000),
      });
      if (!res.ok) {
        return { reachable: false, detail: `HTTP ${res.status}` };
      }
      return { reachable: true, detail: await res.json() };
    } catch (err) {
      return {
        reachable: false,
        detail: err instanceof Error ? err.message : String(err),
      };
    }
  }

  public async ask(
    question: string,
    modelOverride?: string
  ): Promise<Task1AskResponse> {
    try {
      const res = await fetch(`${this.baseUrl}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, model: modelOverride }),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
      if (!res.ok) {
        const text = await res.text();
        return this.fallbackResponse(
          question,
          `Task 1 HTTP ${res.status}: ${text.slice(0, 150)}`
        );
      }
      return (await res.json()) as Task1AskResponse;
    } catch (err) {
      return this.fallbackResponse(
        question,
        `Task 1 unreachable: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  public async learn(params: {
    question: string;
    answer: string;
    tags?: string[];
  }): Promise<boolean> {
    try {
      const res = await fetch(`${this.baseUrl}/learn`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params),
        signal: AbortSignal.timeout(10_000),
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  private fallbackResponse(question: string, reason: string): Task1AskResponse {
    return {
      question,
      answer: "",
      sources: [],
      confidence: 0,
      needs_human: true,
      human_task_id: null,
      reason,
      model_used: "none",
      latency_ms: 0,
      estimated_cost_usd: 0,
    };
  }
}
