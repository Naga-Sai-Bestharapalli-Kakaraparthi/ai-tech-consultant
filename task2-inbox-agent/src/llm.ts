/**
 * Polite, rate-limited LLM client for Task 2 (TypeScript strict mode).
 * Supports Gemini (primary free tier) + optional Groq / OpenRouter for evals.
 */

import type { AppConfig } from "./config.js";
import type { LLMClientInterface, LLMJsonResponse } from "./types.js";

const RETRYABLE_STATUS = new Set([429, 500, 502, 503, 504]);

const MODEL_RATES_PER_1M: Record<string, [number, number]> = {
  "gemini-3.5-flash-lite": [0.1, 0.4],
  "gemini-3.5-flash": [0.15, 0.6],
  "gemma-4-31b-it": [0.0, 0.0],
  "llama-3.3-70b-versatile": [0.59, 0.79],
  "meta-llama/llama-3.3-70b-instruct:free": [0.0, 0.0],
};

export class LLMError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "LLMError";
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function backoffMs(attempt: number): number {
  const base = Math.min(16000, 1000 * 2 ** attempt);
  const jitter = Math.floor(Math.random() * 300) + 50;
  return base + jitter;
}

function estimateCost(
  model: string,
  promptTokens: number,
  completionTokens: number
): number {
  const [inRate, outRate] = MODEL_RATES_PER_1M[model] ?? [0.1, 0.4];
  return Number(
    ((promptTokens * inRate + completionTokens * outRate) / 1_000_000).toFixed(8)
  );
}

function parseJsonObject(rawText: string): Record<string, unknown> {
  const trimmed = rawText.trim();
  const fenced = trimmed.match(/```(?:json)?\s*(\{[\s\S]*?\})\s*```/);
  const jsonSlice = fenced ? fenced[1] : trimmed;
  const parsed: unknown = JSON.parse(jsonSlice);
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Expected JSON object from LLM");
  }
  return parsed as Record<string, unknown>;
}

export class RateLimitedLLMClient implements LLMClientInterface {
  private readonly config: AppConfig;
  private paceQueue: Promise<void> = Promise.resolve();
  private lastRequestMs = 0;

  constructor(config: AppConfig) {
    this.config = config;
  }

  private async pace(): Promise<void> {
    if (this.config.llmMinDelayMs <= 0) return;
    const prev = this.paceQueue;
    let release!: () => void;
    this.paceQueue = new Promise<void>((res) => {
      release = res;
    });
    await prev;
    try {
      const elapsed = Date.now() - this.lastRequestMs;
      if (elapsed < this.config.llmMinDelayMs) {
        await sleep(this.config.llmMinDelayMs - elapsed);
      }
      this.lastRequestMs = Date.now();
    } finally {
      release();
    }
  }

  private async postWithBackoff(
    url: string,
    headers: Record<string, string>,
    payload: unknown
  ): Promise<Record<string, unknown>> {
    const maxRetries = Math.max(0, this.config.llmMaxRetries);
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      await this.pace();
      const controller = new AbortController();
      const timer = setTimeout(
        () => controller.abort(),
        this.config.llmTimeoutMs
      );
      try {
        const res = await fetch(url, {
          method: "POST",
          headers,
          body: JSON.stringify(payload),
          signal: controller.signal,
        });
        clearTimeout(timer);

        if (res.ok) {
          return (await res.json()) as Record<string, unknown>;
        }
        if (RETRYABLE_STATUS.has(res.status) && attempt < maxRetries) {
          const retryAfter = Number(res.headers.get("retry-after"));
          const delayMs =
            Number.isFinite(retryAfter) && retryAfter > 0
              ? Math.min(retryAfter * 1000, 30000)
              : backoffMs(attempt);
          await sleep(delayMs);
          continue;
        }
        const errBody = (await res.text()).slice(0, 300);
        throw new LLMError(`LLM HTTP ${res.status}: ${errBody}`);
      } catch (err) {
        clearTimeout(timer);
        if (err instanceof LLMError) throw err;
        if (attempt >= maxRetries) {
          throw new LLMError(
            `LLM network error: ${err instanceof Error ? err.message : String(err)}`
          );
        }
        await sleep(backoffMs(attempt));
      }
    }
    throw new LLMError("LLM retries exhausted");
  }

  private resolveProvider(modelOverride?: string): {
    provider: "gemini" | "groq" | "openrouter";
    model: string;
  } {
    if (modelOverride) {
      const lower = modelOverride.toLowerCase();
      if (lower.includes("llama") || lower.includes("mixtral")) {
        if (this.config.groqConfigured) {
          return { provider: "groq", model: modelOverride };
        }
        if (this.config.openrouterConfigured) {
          return { provider: "openrouter", model: modelOverride };
        }
      }
      if (modelOverride.includes("/") && this.config.openrouterConfigured) {
        return { provider: "openrouter", model: modelOverride };
      }
      if (this.config.geminiConfigured) {
        return { provider: "gemini", model: modelOverride };
      }
      throw new LLMError(`No API key configured for model '${modelOverride}'`);
    }

    if (this.config.geminiConfigured) {
      return { provider: "gemini", model: this.config.geminiModel };
    }
    if (this.config.groqConfigured) {
      return { provider: "groq", model: this.config.groqModel };
    }
    if (this.config.openrouterConfigured) {
      return { provider: "openrouter", model: this.config.openrouterModel };
    }
    throw new LLMError("No LLM API key configured in .env");
  }

  public async generateJson(params: {
    systemPrompt: string;
    userPrompt: string;
    modelOverride?: string;
  }): Promise<LLMJsonResponse> {
    const { provider, model } = this.resolveProvider(params.modelOverride);
    const started = performance.now();

    if (provider === "gemini") {
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(this.config.geminiApiKey)}`;
      const raw = await this.postWithBackoff(
        url,
        { "Content-Type": "application/json" },
        {
          systemInstruction: { parts: [{ text: params.systemPrompt }] },
          contents: [{ role: "user", parts: [{ text: params.userPrompt }] }],
          generationConfig: {
            temperature: 0.2,
            responseMimeType: "application/json",
          },
        }
      );

      const candidates = raw.candidates as
        | Array<{ content?: { parts?: Array<{ text?: string }> } }>
        | undefined;
      const text =
        candidates?.[0]?.content?.parts?.map((p) => p.text ?? "").join("") ?? "";
      if (!text) throw new LLMError("Gemini returned empty text");

      const data = parseJsonObject(text);
      const usage = (raw.usageMetadata ?? {}) as Record<string, number>;
      const promptTokens = Number(usage.promptTokenCount ?? 0);
      const completionTokens = Number(usage.candidatesTokenCount ?? 0);

      return {
        data,
        modelUsed: model,
        provider: "gemini",
        promptTokens,
        completionTokens,
        estimatedCostUsd: estimateCost(model, promptTokens, completionTokens),
        latencyMs: Number((performance.now() - started).toFixed(2)),
      };
    }

    const endpoint =
      provider === "groq"
        ? "https://api.groq.com/openai/v1/chat/completions"
        : "https://openrouter.ai/api/v1/chat/completions";
    const apiKey =
      provider === "groq"
        ? this.config.groqApiKey
        : this.config.openrouterApiKey;

    const raw = await this.postWithBackoff(
      endpoint,
      {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      {
        model,
        temperature: 0.2,
        response_format: { type: "json_object" },
        messages: [
          { role: "system", content: params.systemPrompt },
          { role: "user", content: params.userPrompt },
        ],
      }
    );

    const choices = raw.choices as
      | Array<{ message?: { content?: string } }>
      | undefined;
    const text = choices?.[0]?.message?.content ?? "";
    if (!text) throw new LLMError(`${provider} returned empty text`);

    const data = parseJsonObject(text);
    const usage = (raw.usage ?? {}) as Record<string, number>;
    const promptTokens = Number(usage.prompt_tokens ?? 0);
    const completionTokens = Number(usage.completion_tokens ?? 0);

    return {
      data,
      modelUsed: model,
      provider,
      promptTokens,
      completionTokens,
      estimatedCostUsd: estimateCost(model, promptTokens, completionTokens),
      latencyMs: Number((performance.now() - started).toFixed(2)),
    };
  }
}
