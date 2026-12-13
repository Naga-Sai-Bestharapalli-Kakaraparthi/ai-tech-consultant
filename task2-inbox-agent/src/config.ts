/**
 * Configuration loader for Task 2 (Inbox Agent).
 * Reads shared settings from the monorepo root `.env`.
 */

import path from "node:path";
import { fileURLToPath } from "node:url";
import dotenv from "dotenv";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const TASK2_DIR = path.resolve(__dirname, "..");
export const REPO_ROOT = path.resolve(TASK2_DIR, "..");

dotenv.config({ path: path.join(REPO_ROOT, ".env"), override: false });

function isRealKey(value: string | undefined): boolean {
  if (!value) return false;
  const trimmed = value.trim();
  return trimmed.length > 0 && !trimmed.startsWith("your_");
}

export interface AppConfig {
  port: number;
  dbPath: string;
  task1Url: string;
  geminiApiKey: string;
  geminiModel: string;
  groqApiKey: string;
  groqModel: string;
  openrouterApiKey: string;
  openrouterModel: string;
  autonomyStreakThreshold: number;
  llmMinDelayMs: number;
  llmMaxRetries: number;
  llmTimeoutMs: number;
  geminiConfigured: boolean;
  groqConfigured: boolean;
  openrouterConfigured: boolean;
}

export function getConfig(overrides?: Partial<AppConfig>): AppConfig {
  const geminiApiKey = (process.env.GEMINI_API_KEY ?? "").trim();
  const groqApiKey = (process.env.GROQ_API_KEY ?? "").trim();
  const openrouterApiKey = (process.env.OPENROUTER_API_KEY ?? "").trim();

  const base: AppConfig = {
    port: Number(process.env.TASK2_PORT ?? 8002),
    dbPath:
      process.env.TASK2_DB_PATH ??
      path.join(TASK2_DIR, "data", "task2.db"),
    task1Url: (process.env.TASK1_URL ?? "http://localhost:8001").replace(/\/+$/, ""),
    geminiApiKey,
    geminiModel: (process.env.GEMINI_MODEL ?? "gemini-3.5-flash-lite").trim(),
    groqApiKey,
    groqModel: (process.env.GROQ_MODEL ?? "llama-3.3-70b-versatile").trim(),
    openrouterApiKey,
    openrouterModel: (
      process.env.OPENROUTER_MODEL ?? "meta-llama/llama-3.3-70b-instruct:free"
    ).trim(),
    autonomyStreakThreshold: Number(process.env.AUTONOMY_STREAK_THRESHOLD ?? 20),
    llmMinDelayMs: Math.round(
      Number(process.env.LLM_MIN_DELAY_SECONDS ?? 0.5) * 1000
    ),
    llmMaxRetries: Number(process.env.LLM_MAX_RETRIES ?? 4),
    llmTimeoutMs: Math.round(
      Number(process.env.LLM_TIMEOUT_SECONDS ?? 30) * 1000
    ),
    geminiConfigured: isRealKey(geminiApiKey),
    groqConfigured: isRealKey(groqApiKey),
    openrouterConfigured: isRealKey(openrouterApiKey),
  };

  return { ...base, ...overrides };
}
