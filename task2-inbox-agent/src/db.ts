/**
 * SQLite persistence layer for Task 2 using Node's built-in `node:sqlite`.
 * Manages emails, per-category 20-streak autonomy state, and audit logs.
 */

import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import {
  EMAIL_CATEGORIES,
  type CategoryAutonomyRecord,
  type EmailCategory,
  type EmailPriority,
  type EmailRecord,
  type EmailStatus,
  type FeedbackEventRecord,
} from "./types.js";

export function utcNowIso(): string {
  return new Date().toISOString();
}

export class Task2Database {
  public readonly db: DatabaseSync;

  constructor(dbPath: string) {
    if (dbPath !== ":memory:") {
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    }
    this.db = new DatabaseSync(dbPath);
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec("PRAGMA journal_mode = WAL;");
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS emails (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sender_email TEXT NOT NULL,
        sender_name TEXT NOT NULL DEFAULT '',
        subject TEXT NOT NULL,
        body TEXT NOT NULL,
        category TEXT,
        priority TEXT NOT NULL DEFAULT 'normal',
        triage_reason TEXT NOT NULL DEFAULT '',
        draft_reply TEXT NOT NULL DEFAULT '',
        final_reply TEXT NOT NULL DEFAULT '',
        confidence REAL NOT NULL DEFAULT 0.0,
        task1_needs_human INTEGER NOT NULL DEFAULT 0,
        task1_sources_json TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL DEFAULT 'pending',
        human_action TEXT,
        edit_distance_ratio REAL NOT NULL DEFAULT 0.0,
        model_used TEXT NOT NULL DEFAULT '',
        latency_ms REAL NOT NULL DEFAULT 0.0,
        estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        sent_at TEXT
      );

      CREATE TABLE IF NOT EXISTS category_autonomy (
        category TEXT PRIMARY KEY,
        streak_count INTEGER NOT NULL DEFAULT 0,
        autonomy_unlocked INTEGER NOT NULL DEFAULT 0,
        total_sent INTEGER NOT NULL DEFAULT 0,
        total_unchanged INTEGER NOT NULL DEFAULT 0,
        total_edited INTEGER NOT NULL DEFAULT 0,
        total_custom INTEGER NOT NULL DEFAULT 0,
        total_autonomous INTEGER NOT NULL DEFAULT 0,
        revocation_count INTEGER NOT NULL DEFAULT 0,
        last_revoked_reason TEXT NOT NULL DEFAULT '',
        updated_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS feedback_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email_id INTEGER NOT NULL,
        category TEXT NOT NULL,
        action TEXT NOT NULL,
        streak_before INTEGER NOT NULL,
        streak_after INTEGER NOT NULL,
        autonomy_before INTEGER NOT NULL,
        autonomy_after INTEGER NOT NULL,
        note TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        FOREIGN KEY (email_id) REFERENCES emails(id)
      );
    `);

    const now = utcNowIso();
    const insertCat = this.db.prepare(`
      INSERT OR IGNORE INTO category_autonomy (category, updated_at)
      VALUES (?, ?)
    `);
    for (const cat of EMAIL_CATEGORIES) {
      insertCat.run(cat, now);
    }
  }

  public close(): void {
    this.db.close();
  }

  public insertEmail(params: {
    senderEmail: string;
    senderName: string;
    subject: string;
    body: string;
  }): EmailRecord {
    const now = utcNowIso();
    const res = this.db
      .prepare(
        `INSERT INTO emails (sender_email, sender_name, subject, body, status, created_at, updated_at)
         VALUES (?, ?, ?, ?, 'pending', ?, ?)`
      )
      .run(
        params.senderEmail,
        params.senderName,
        params.subject,
        params.body,
        now,
        now
      );
    const created = this.getEmailById(Number(res.lastInsertRowid));
    if (!created) {
      throw new Error("Failed to read inserted email");
    }
    return created;
  }

  public getEmailById(id: number): EmailRecord | null {
    const row = this.db
      .prepare("SELECT * FROM emails WHERE id = ?")
      .get(id) as EmailRecord | undefined;
    return row ?? null;
  }

  public listEmails(filters?: {
    status?: string;
    category?: string;
    limit?: number;
  }): EmailRecord[] {
    const clauses: string[] = [];
    const args: Array<string | number> = [];

    if (filters?.status) {
      clauses.push("status = ?");
      args.push(filters.status);
    }
    if (filters?.category) {
      clauses.push("category = ?");
      args.push(filters.category);
    }

    const where = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
    const limit = Math.max(1, Math.min(filters?.limit ?? 100, 500));
    args.push(limit);

    return this.db
      .prepare(`SELECT * FROM emails ${where} ORDER BY id DESC LIMIT ?`)
      .all(...args) as unknown as EmailRecord[];
  }

  public updateEmailDraft(params: {
    id: number;
    category: EmailCategory;
    priority: EmailPriority;
    triageReason: string;
    draftReply: string;
    confidence: number;
    task1NeedsHuman: boolean;
    task1SourcesJson: string;
    status: EmailStatus;
    humanAction?: string | null;
    finalReply?: string;
    sentAt?: string | null;
    modelUsed: string;
    latencyMs: number;
    estimatedCostUsd: number;
  }): EmailRecord {
    const now = utcNowIso();
    this.db
      .prepare(
        `UPDATE emails
         SET category = ?, priority = ?, triage_reason = ?, draft_reply = ?,
             final_reply = ?, confidence = ?, task1_needs_human = ?,
             task1_sources_json = ?, status = ?, human_action = ?,
             model_used = ?, latency_ms = ?, estimated_cost_usd = ?,
             updated_at = ?, sent_at = ?
         WHERE id = ?`
      )
      .run(
        params.category,
        params.priority,
        params.triageReason,
        params.draftReply,
        params.finalReply ?? "",
        params.confidence,
        params.task1NeedsHuman ? 1 : 0,
        params.task1SourcesJson,
        params.status,
        params.humanAction ?? null,
        params.modelUsed,
        params.latencyMs,
        params.estimatedCostUsd,
        now,
        params.sentAt ?? null,
        params.id
      );

    const updated = this.getEmailById(params.id);
    if (!updated) {
      throw new Error(`Email ${params.id} not found after update`);
    }
    return updated;
  }

  public getAutonomy(category: EmailCategory): CategoryAutonomyRecord {
    const row = this.db
      .prepare("SELECT * FROM category_autonomy WHERE category = ?")
      .get(category) as CategoryAutonomyRecord | undefined;
    if (!row) {
      throw new Error(`Unknown category: ${category}`);
    }
    return row;
  }

  public listAutonomy(): CategoryAutonomyRecord[] {
    return this.db
      .prepare("SELECT * FROM category_autonomy ORDER BY category ASC")
      .all() as unknown as CategoryAutonomyRecord[];
  }

  public recordAutonomousSend(category: EmailCategory): void {
    const now = utcNowIso();
    this.db
      .prepare(
        `UPDATE category_autonomy
         SET total_sent = total_sent + 1,
             total_autonomous = total_autonomous + 1,
             updated_at = ?
         WHERE category = ?`
      )
      .run(now, category);
  }

  public markEmailHumanSent(params: {
    emailId: number;
    finalReply: string;
    action: string;
    editDistanceRatio: number;
  }): EmailRecord {
    const now = utcNowIso();
    this.db
      .prepare(
        `UPDATE emails
         SET final_reply = ?, status = 'sent_by_human', human_action = ?,
             edit_distance_ratio = ?, updated_at = ?, sent_at = ?
         WHERE id = ?`
      )
      .run(
        params.finalReply,
        params.action,
        params.editDistanceRatio,
        now,
        now,
        params.emailId
      );
    const updated = this.getEmailById(params.emailId);
    if (!updated) throw new Error(`Email ${params.emailId} not found`);
    return updated;
  }

  public updateAutonomyOnFeedback(params: {
    emailId: number;
    category: EmailCategory;
    action: "send_as_is" | "edit" | "custom_reply" | "quality_drop";
    streakThreshold: number;
    note?: string;
  }): { autonomy: CategoryAutonomyRecord; event: FeedbackEventRecord } {
    const current = this.getAutonomy(params.category);
    const streakBefore = current.streak_count;
    const autonomyBefore = current.autonomy_unlocked;

    let streakAfter = streakBefore;
    let autonomyAfter = autonomyBefore;
    let revocationDelta = 0;
    let revokedReason = current.last_revoked_reason;

    let totalSentDelta = 0;
    let unchangedDelta = 0;
    let editedDelta = 0;
    let customDelta = 0;

    if (params.action === "send_as_is") {
      streakAfter = streakBefore + 1;
      totalSentDelta = 1;
      unchangedDelta = 1;
      if (streakAfter >= params.streakThreshold) {
        autonomyAfter = 1;
      }
    } else {
      // Any edit, custom reply, or quality drop resets streak to 0 and revokes autonomy if active.
      streakAfter = 0;
      if (autonomyBefore === 1) {
        autonomyAfter = 0;
        revocationDelta = 1;
        revokedReason =
          params.note ||
          (params.action === "edit"
            ? "human_edited_draft"
            : params.action === "custom_reply"
              ? "custom_reply_required"
              : "quality_drop_reported");
      }
      if (params.action === "edit") {
        totalSentDelta = 1;
        editedDelta = 1;
      } else if (params.action === "custom_reply") {
        totalSentDelta = 1;
        customDelta = 1;
      }
    }

    const now = utcNowIso();
    this.db
      .prepare(
        `UPDATE category_autonomy
         SET streak_count = ?,
             autonomy_unlocked = ?,
             total_sent = total_sent + ?,
             total_unchanged = total_unchanged + ?,
             total_edited = total_edited + ?,
             total_custom = total_custom + ?,
             revocation_count = revocation_count + ?,
             last_revoked_reason = ?,
             updated_at = ?
         WHERE category = ?`
      )
      .run(
        streakAfter,
        autonomyAfter,
        totalSentDelta,
        unchangedDelta,
        editedDelta,
        customDelta,
        revocationDelta,
        revokedReason,
        now,
        params.category
      );

    const evtRes = this.db
      .prepare(
        `INSERT INTO feedback_events (
          email_id, category, action, streak_before, streak_after,
          autonomy_before, autonomy_after, note, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        params.emailId,
        params.category,
        params.action,
        streakBefore,
        streakAfter,
        autonomyBefore,
        autonomyAfter,
        params.note ?? "",
        now
      );

    const event = this.db
      .prepare("SELECT * FROM feedback_events WHERE id = ?")
      .get(Number(evtRes.lastInsertRowid)) as unknown as FeedbackEventRecord;

    return { autonomy: this.getAutonomy(params.category), event };
  }

  public getStats(): {
    totalEmails: number;
    awaitingHuman: number;
    sentByHuman: number;
    sentAutonomous: number;
    unlockedCategories: string[];
  } {
    const total = this.db
      .prepare("SELECT COUNT(*) as c FROM emails")
      .get() as { c: number };
    const awaiting = this.db
      .prepare("SELECT COUNT(*) as c FROM emails WHERE status = 'awaiting_human'")
      .get() as { c: number };
    const human = this.db
      .prepare("SELECT COUNT(*) as c FROM emails WHERE status = 'sent_by_human'")
      .get() as { c: number };
    const auto = this.db
      .prepare("SELECT COUNT(*) as c FROM emails WHERE status = 'sent_autonomous'")
      .get() as { c: number };
    const unlocked = this.db
      .prepare(
        "SELECT category FROM category_autonomy WHERE autonomy_unlocked = 1 ORDER BY category"
      )
      .all() as Array<{ category: string }>;

    return {
      totalEmails: Number(total.c),
      awaitingHuman: Number(awaiting.c),
      sentByHuman: Number(human.c),
      sentAutonomous: Number(auto.c),
      unlockedCategories: unlocked.map((r) => r.category),
    };
  }
}
