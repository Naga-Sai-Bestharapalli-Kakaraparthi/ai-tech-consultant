/**
 * Shared TypeScript types for Task 2: Inbox Agent.
 * Strict mode enforced across all modules.
 */

export const EMAIL_CATEGORIES = [
  "how-to",
  "new_project",
  "refund",
  "complaint",
  "quote",
  "follow-up",
] as const;

export type EmailCategory = (typeof EMAIL_CATEGORIES)[number];

export type EmailPriority = "low" | "normal" | "high" | "urgent";

export type EmailStatus =
  | "pending"
  | "awaiting_human"
  | "sent_by_human"
  | "sent_autonomous"
  | "failed";

export type HumanAction = "send_as_is" | "edit" | "custom_reply";

export interface EmailRecord {
  id: number;
  sender_email: string;
  sender_name: string;
  subject: string;
  body: string;
  category: EmailCategory | null;
  priority: EmailPriority;
  triage_reason: string;
  draft_reply: string;
  final_reply: string;
  confidence: number;
  task1_needs_human: number;
  task1_sources_json: string;
  status: EmailStatus;
  human_action: string | null;
  edit_distance_ratio: number;
  model_used: string;
  latency_ms: number;
  estimated_cost_usd: number;
  created_at: string;
  updated_at: string;
  sent_at: string | null;
}

export interface CategoryAutonomyRecord {
  category: EmailCategory;
  streak_count: number;
  autonomy_unlocked: number;
  total_sent: number;
  total_unchanged: number;
  total_edited: number;
  total_custom: number;
  total_autonomous: number;
  revocation_count: number;
  last_revoked_reason: string;
  updated_at: string;
}

export interface FeedbackEventRecord {
  id: number;
  email_id: number;
  category: EmailCategory;
  action: string;
  streak_before: number;
  streak_after: number;
  autonomy_before: number;
  autonomy_after: number;
  note: string;
  created_at: string;
}

export interface Task1Source {
  type: string;
  id: string;
  title: string;
  url: string;
}

export interface Task1AskResponse {
  question: string;
  answer: string;
  sources: Task1Source[];
  confidence: number;
  needs_human: boolean;
  human_task_id: number | null;
  reason: string;
  model_used: string;
  latency_ms: number;
  estimated_cost_usd: number;
}

export interface LLMJsonResponse {
  data: Record<string, unknown>;
  modelUsed: string;
  provider: string;
  promptTokens: number;
  completionTokens: number;
  estimatedCostUsd: number;
  latencyMs: number;
}

export interface LLMClientInterface {
  generateJson(params: {
    systemPrompt: string;
    userPrompt: string;
    modelOverride?: string;
  }): Promise<LLMJsonResponse>;
}

export interface Task1ClientInterface {
  health(): Promise<{ reachable: boolean; detail?: unknown }>;
  ask(question: string, modelOverride?: string): Promise<Task1AskResponse>;
  learn(params: {
    question: string;
    answer: string;
    tags?: string[];
  }): Promise<boolean>;
}
