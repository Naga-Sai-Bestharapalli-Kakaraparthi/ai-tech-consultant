/**
 * Email triage, Task 1 knowledge lookup, draft generation, and
 * 20-streak autonomous sending / human feedback workflow.
 */

import type { AppConfig } from "./config.js";
import type { Task2Database } from "./db.js";
import {
  EMAIL_CATEGORIES,
  type CategoryAutonomyRecord,
  type EmailCategory,
  type EmailPriority,
  type EmailRecord,
  type FeedbackEventRecord,
  type HumanAction,
  type LLMClientInterface,
  type Task1AskResponse,
  type Task1ClientInterface,
} from "./types.js";

const TRIAGE_SYSTEM_PROMPT = `You are the Inbox Triage Agent for an AI Tech Consultant.
Classify the customer email into one category and priority, and write a clean search query for the Knowledge Brain.
Valid categories: "how-to", "new_project", "refund", "complaint", "quote", "follow-up".
Valid priorities: "low", "normal", "high", "urgent".
Return strictly JSON:
{
  "category": "...",
  "priority": "...",
  "reason": "1 concise sentence",
  "knowledge_query": "short search question to ask the Knowledge Brain"
}`;

const DRAFT_SYSTEM_PROMPT = `You are an AI Tech Consultant drafting a helpful, concise, polite email reply.
Rules:
1. Ground any product/feature/how-to details strictly in the Knowledge Brain answer and sources provided.
2. Never invent prices, refund approvals, or timelines not supported by the context.
3. For refunds or serious complaints, acknowledge empathetically and state clearly what a specialist will review if details are missing.
4. Return strictly JSON:
{
  "draft_reply": "complete ready-to-send email reply body",
  "confidence": 0.0,
  "needs_human_review": false
}`;

function normalizeCategory(raw: unknown): EmailCategory {
  if (typeof raw === "string") {
    const cleaned = raw.trim().toLowerCase() as EmailCategory;
    if (EMAIL_CATEGORIES.includes(cleaned)) return cleaned;
  }
  return "follow-up";
}

function normalizePriority(raw: unknown): EmailPriority {
  if (raw === "low" || raw === "normal" || raw === "high" || raw === "urgent") {
    return raw;
  }
  return "normal";
}

/** Deterministic fallback classifier if the LLM is unavailable. */
export function fallbackTriage(
  subject: string,
  body: string
): { category: EmailCategory; priority: EmailPriority; reason: string } {
  const text = `${subject} ${body}`.toLowerCase();
  if (/\b(refund|chargeback|cancel|money back|overcharged)\b/.test(text)) {
    return {
      category: "refund",
      priority: "high",
      reason: "Keyword match: refund/billing request",
    };
  }
  if (/\b(broken|terrible|unacceptable|bug|crash|angry|disappointed|complaint)\b/.test(text)) {
    return {
      category: "complaint",
      priority: "urgent",
      reason: "Keyword match: customer complaint/issue",
    };
  }
  if (/\b(quote|pricing|cost|how much|estimate|budget|retainer)\b/.test(text)) {
    return {
      category: "quote",
      priority: "normal",
      reason: "Keyword match: pricing or quote inquiry",
    };
  }
  if (/\b(build|new project|custom integration|migration|redesign|kickoff|scope)\b/.test(text)) {
    return {
      category: "new_project",
      priority: "normal",
      reason: "Keyword match: new project inquiry",
    };
  }
  if (/\b(how to|how do i|configure|setting|setup|enable|where can i|ssl|dns|import)\b/.test(text)) {
    return {
      category: "how-to",
      priority: "normal",
      reason: "Keyword match: product configuration/how-to question",
    };
  }
  return {
    category: "follow-up",
    priority: "normal",
    reason: "Default follow-up classification",
  };
}

/** Simple normalized word-difference ratio between draft and human reply (0.0 to 1.0). */
export function computeEditDistanceRatio(draft: string, finalText: string): number {
  const a = draft.trim();
  const b = finalText.trim();
  if (a === b) return 0;
  if (!a || !b) return 1;
  const wordsA = new Set(a.toLowerCase().split(/\s+/));
  const wordsB = new Set(b.toLowerCase().split(/\s+/));
  let intersection = 0;
  for (const w of wordsA) {
    if (wordsB.has(w)) intersection++;
  }
  const union = wordsA.size + wordsB.size - intersection;
  return union === 0 ? 0 : Number((1 - intersection / union).toFixed(3));
}

export class InboxAgentService {
  private readonly config: AppConfig;
  private readonly db: Task2Database;
  private readonly llm: LLMClientInterface;
  private readonly task1: Task1ClientInterface;

  constructor(
    config: AppConfig,
    db: Task2Database,
    llm: LLMClientInterface,
    task1: Task1ClientInterface
  ) {
    this.config = config;
    this.db = db;
    this.llm = llm;
    this.task1 = task1;
  }

  public async processEmail(
    emailId: number,
    modelOverride?: string
  ): Promise<{
    email: EmailRecord;
    task1Result: Task1AskResponse;
    autonomy: CategoryAutonomyRecord;
    autoSent: boolean;
  }> {
    const email = this.db.getEmailById(emailId);
    if (!email) {
      throw new Error(`Email ${emailId} not found`);
    }

    const started = performance.now();
    let totalCost = 0;
    let modelUsed = "fallback";

    // Step 1: Triage email into category + priority + Task 1 query
    let category: EmailCategory;
    let priority: EmailPriority;
    let triageReason: string;
    let knowledgeQuery = `${email.subject}\n${email.body}`.slice(0, 600);

    try {
      const triageRes = await this.llm.generateJson({
        systemPrompt: TRIAGE_SYSTEM_PROMPT,
        userPrompt: `From: ${email.sender_name} <${email.sender_email}>\nSubject: ${email.subject}\n\n${email.body}`,
        modelOverride,
      });
      category = normalizeCategory(triageRes.data.category);
      priority = normalizePriority(triageRes.data.priority);
      triageReason = String(triageRes.data.reason ?? "LLM triage");
      const q = String(triageRes.data.knowledge_query ?? "").trim();
      if (q.length >= 4) knowledgeQuery = q;
      totalCost += triageRes.estimatedCostUsd;
      modelUsed = triageRes.modelUsed;
    } catch {
      const fb = fallbackTriage(email.subject, email.body);
      category = fb.category;
      priority = fb.priority;
      triageReason = `${fb.reason} (LLM fallback)`;
    }

    // Step 2: Query Task 1 strictly over HTTP
    const task1Result = await this.task1.ask(knowledgeQuery, modelOverride);
    totalCost += task1Result.estimated_cost_usd;

    // Step 3: Draft customer reply grounded in Task 1 response
    let draftReply = "";
    let confidence = task1Result.confidence;
    let needsHumanReview = task1Result.needs_human;

    try {
      const sourcesSummary = task1Result.sources
        .map((s) => `- ${s.title} (${s.url})`)
        .join("\n");
      const draftRes = await this.llm.generateJson({
        systemPrompt: DRAFT_SYSTEM_PROMPT,
        userPrompt: [
          `Customer: ${email.sender_name || email.sender_email}`,
          `Category: ${category} | Priority: ${priority}`,
          `Subject: ${email.subject}`,
          `Email Body:\n${email.body}`,
          `\nKnowledge Brain Answer (needs_human=${task1Result.needs_human}, confidence=${task1Result.confidence}):\n${task1Result.answer}`,
          sourcesSummary ? `\nSources:\n${sourcesSummary}` : "",
        ].join("\n"),
        modelOverride,
      });

      draftReply = String(draftRes.data.draft_reply ?? "").trim();
      const rawConf = Number(draftRes.data.confidence ?? task1Result.confidence);
      if (Number.isFinite(rawConf)) {
        confidence = Math.max(0, Math.min(1, rawConf));
      }
      needsHumanReview =
        Boolean(draftRes.data.needs_human_review) || task1Result.needs_human;
      totalCost += draftRes.estimatedCostUsd;
      modelUsed = draftRes.modelUsed;
    } catch {
      draftReply = this.buildFallbackDraft(email, category, task1Result);
      needsHumanReview = true;
      confidence = Math.min(confidence, 0.4);
    }

    if (!draftReply) {
      draftReply = this.buildFallbackDraft(email, category, task1Result);
      needsHumanReview = true;
    }

    // Step 4: Check 20-streak autonomous sending gate
    const autonomy = this.db.getAutonomy(category);
    const canAutoSend =
      autonomy.autonomy_unlocked === 1 &&
      !needsHumanReview &&
      !task1Result.needs_human &&
      confidence >= 0.75;

    const latencyMs = Number((performance.now() - started).toFixed(2));
    const nowIso = new Date().toISOString();

    const updated = this.db.updateEmailDraft({
      id: email.id,
      category,
      priority,
      triageReason,
      draftReply,
      confidence,
      task1NeedsHuman: task1Result.needs_human,
      task1SourcesJson: JSON.stringify(task1Result.sources),
      status: canAutoSend ? "sent_autonomous" : "awaiting_human",
      humanAction: canAutoSend ? "autonomous" : null,
      finalReply: canAutoSend ? draftReply : "",
      sentAt: canAutoSend ? nowIso : null,
      modelUsed,
      latencyMs,
      estimatedCostUsd: Number(totalCost.toFixed(8)),
    });

    if (canAutoSend) {
      this.db.recordAutonomousSend(category);
    }

    return {
      email: updated,
      task1Result,
      autonomy: this.db.getAutonomy(category),
      autoSent: canAutoSend,
    };
  }

  public async applyHumanFeedback(params: {
    emailId: number;
    action: HumanAction;
    finalReply?: string;
    qualityOk?: boolean;
    note?: string;
    teachTask1?: boolean;
  }): Promise<{
    email: EmailRecord;
    autonomy: CategoryAutonomyRecord;
    event: FeedbackEventRecord;
    taughtTask1: boolean;
  }> {
    const email = this.db.getEmailById(params.emailId);
    if (!email) {
      throw new Error(`Email ${params.emailId} not found`);
    }
    const category: EmailCategory = email.category ?? "follow-up";

    let chosenReply = email.draft_reply;
    if (params.action === "edit" || params.action === "custom_reply") {
      const provided = (params.finalReply ?? "").trim();
      if (provided.length < 2) {
        throw new Error(
          `final_reply is required when action is '${params.action}'`
        );
      }
      chosenReply = provided;
    } else if (!chosenReply.trim()) {
      throw new Error("Cannot send_as_is when draft_reply is empty");
    }

    const editRatio = computeEditDistanceRatio(email.draft_reply, chosenReply);
    // If human marked action='send_as_is' but flagged quality_ok=false, treat as quality drop.
    const autonomyAction =
      params.qualityOk === false ? "quality_drop" : params.action;

    const updatedEmail = this.db.markEmailHumanSent({
      emailId: email.id,
      finalReply: chosenReply,
      action: params.action,
      editDistanceRatio: editRatio,
    });

    const { autonomy, event } = this.db.updateAutonomyOnFeedback({
      emailId: email.id,
      category,
      action: autonomyAction,
      streakThreshold: this.config.autonomyStreakThreshold,
      note: params.note,
    });

    let taughtTask1 = false;
    if (
      params.teachTask1 &&
      (params.action === "edit" || params.action === "custom_reply")
    ) {
      taughtTask1 = await this.task1.learn({
        question: `${email.subject}: ${email.body}`.slice(0, 500),
        answer: chosenReply,
        tags: [category, "inbox-feedback"],
      });
    }

    return { email: updatedEmail, autonomy, event, taughtTask1 };
  }

  public reportQualityDrop(params: {
    category: EmailCategory;
    emailId?: number;
    reason?: string;
  }): { autonomy: CategoryAutonomyRecord; event: FeedbackEventRecord } {
    const targetEmailId =
      params.emailId ??
      this.db.listEmails({ category: params.category, limit: 1 })[0]?.id;
    if (!targetEmailId) {
      throw new Error(
        `No email found for category '${params.category}' to attach audit event`
      );
    }
    return this.db.updateAutonomyOnFeedback({
      emailId: targetEmailId,
      category: params.category,
      action: "quality_drop",
      streakThreshold: this.config.autonomyStreakThreshold,
      note: params.reason || "post_send_quality_drop",
    });
  }

  private buildFallbackDraft(
    email: EmailRecord,
    category: EmailCategory,
    task1Result: Task1AskResponse
  ): string {
    const greeting = `Hi ${email.sender_name || "there"},\n\n`;
    if (task1Result.answer && !task1Result.needs_human) {
      return `${greeting}Thanks for reaching out about "${email.subject}".\n\n${task1Result.answer}\n\nPlease let us know if you need any further assistance.\n\nBest regards,\nAI Tech Consulting Team`;
    }
    return `${greeting}Thanks for your message regarding "${email.subject}" (category: ${category}). A consultant from our team is reviewing the details and will follow up shortly.\n\nBest regards,\nAI Tech Consulting Team`;
  }
}
