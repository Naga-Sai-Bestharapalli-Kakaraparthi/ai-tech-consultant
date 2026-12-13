/**
 * Express HTTP API for Task 2 (Inbox Agent on port 8002).
 * Uses dependency injection so automated tests can swap DB/LLM/Task1 cleanly.
 */

import fs from "node:fs";
import path from "node:path";
import express, { type Request, type Response } from "express";
import { z } from "zod";
import { TASK2_DIR, type AppConfig } from "./config.js";
import type { Task2Database } from "./db.js";
import { InboxAgentService } from "./triage.js";
import {
  EMAIL_CATEGORIES,
  type EmailCategory,
  type LLMClientInterface,
  type Task1ClientInterface,
} from "./types.js";

const CreateEmailSchema = z.object({
  sender_email: z.string().email("Valid sender_email is required"),
  sender_name: z.string().max(120).optional().default(""),
  subject: z.string().trim().min(2, "subject must not be blank").max(300),
  body: z.string().trim().min(2, "body must not be blank").max(15000),
  auto_process: z.boolean().optional().default(true),
  model: z.string().trim().min(1).optional(),
});

const ProcessEmailSchema = z.object({
  model: z.string().trim().min(1).optional(),
});

const FeedbackSchema = z.object({
  action: z.enum(["send_as_is", "edit", "custom_reply"]),
  final_reply: z.string().max(15000).optional(),
  quality_ok: z.boolean().optional().default(true),
  note: z.string().max(500).optional().default(""),
  teach_task1: z.boolean().optional().default(false),
});

const SeedSchema = z.object({
  limit: z.number().int().min(1).max(200).optional(),
  process_count: z.number().int().min(0).max(20).optional().default(0),
});

const QualityDropSchema = z.object({
  email_id: z.number().int().positive().optional(),
  reason: z.string().max(300).optional().default("quality_drop_reported"),
});

export function createApp(deps: {
  config: AppConfig;
  db: Task2Database;
  llm: LLMClientInterface;
  task1: Task1ClientInterface;
}): express.Express {
  const app = express();
  app.use(express.json({ limit: "1mb" }));

  const service = new InboxAgentService(
    deps.config,
    deps.db,
    deps.llm,
    deps.task1
  );

  app.get("/health", async (_req: Request, res: Response) => {
    const task1Status = await deps.task1.health();
    res.json({
      status: "ok",
      service: "task2-inbox-agent",
      port: deps.config.port,
      db_path: deps.config.dbPath,
      task1_url: deps.config.task1Url,
      task1_reachable: task1Status.reachable,
      llm_configured: {
        gemini: deps.config.geminiConfigured,
        groq: deps.config.groqConfigured,
        openrouter: deps.config.openrouterConfigured,
      },
      autonomy_streak_threshold: deps.config.autonomyStreakThreshold,
      stats: deps.db.getStats(),
    });
  });

  app.post("/emails", async (req: Request, res: Response) => {
    const parsed = CreateEmailSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({
        error: "Invalid email payload",
        details: parsed.error.flatten(),
      });
      return;
    }

    const email = deps.db.insertEmail({
      senderEmail: parsed.data.sender_email,
      senderName: parsed.data.sender_name,
      subject: parsed.data.subject,
      body: parsed.data.body,
    });

    if (!parsed.data.auto_process) {
      res.status(201).json({ email });
      return;
    }

    const processed = await service.processEmail(email.id, parsed.data.model);
    res.status(201).json(processed);
  });

  app.post("/emails/seed", async (req: Request, res: Response) => {
    const parsed = SeedSchema.safeParse(req.body ?? {});
    if (!parsed.success) {
      res.status(400).json({ error: "Invalid seed parameters" });
      return;
    }

    const seedPath = path.join(TASK2_DIR, "data", "sample_emails.json");
    if (!fs.existsSync(seedPath)) {
      res.status(404).json({ error: "sample_emails.json not found" });
      return;
    }

    const raw = JSON.parse(fs.readFileSync(seedPath, "utf-8")) as Array<{
      sender_email: string;
      sender_name?: string;
      subject: string;
      body: string;
    }>;
    const subset = parsed.data.limit ? raw.slice(0, parsed.data.limit) : raw;

    const insertedIds: number[] = [];
    for (const item of subset) {
      const rec = deps.db.insertEmail({
        senderEmail: item.sender_email,
        senderName: item.sender_name ?? "",
        subject: item.subject,
        body: item.body,
      });
      insertedIds.push(rec.id);
    }

    const processedIds: number[] = [];
    for (const id of insertedIds.slice(0, parsed.data.process_count)) {
      await service.processEmail(id);
      processedIds.push(id);
    }

    res.status(201).json({
      seeded_count: insertedIds.length,
      processed_count: processedIds.length,
      first_id: insertedIds[0] ?? null,
      last_id: insertedIds[insertedIds.length - 1] ?? null,
    });
  });

  app.get("/emails", (req: Request, res: Response) => {
    const status =
      typeof req.query.status === "string" ? req.query.status : undefined;
    const category =
      typeof req.query.category === "string" ? req.query.category : undefined;
    const limit =
      typeof req.query.limit === "string" ? Number(req.query.limit) : 100;

    const rows = deps.db.listEmails({
      status,
      category,
      limit: Number.isFinite(limit) ? limit : 100,
    });
    res.json({ count: rows.length, emails: rows });
  });

  app.get("/emails/:id", (req: Request, res: Response) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: "Invalid email id" });
      return;
    }
    const email = deps.db.getEmailById(id);
    if (!email) {
      res.status(404).json({ error: "Email not found" });
      return;
    }
    res.json({ email });
  });

  app.post("/emails/:id/process", async (req: Request, res: Response) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: "Invalid email id" });
      return;
    }
    const parsed = ProcessEmailSchema.safeParse(req.body ?? {});
    if (!parsed.success) {
      res.status(400).json({ error: "Invalid process request" });
      return;
    }
    try {
      const result = await service.processEmail(id, parsed.data.model);
      res.json(result);
    } catch (err) {
      res.status(404).json({
        error: err instanceof Error ? err.message : "Failed to process email",
      });
    }
  });

  app.post("/emails/:id/feedback", async (req: Request, res: Response) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: "Invalid email id" });
      return;
    }
    const parsed = FeedbackSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({
        error: "Invalid feedback payload",
        details: parsed.error.flatten(),
      });
      return;
    }

    try {
      const result = await service.applyHumanFeedback({
        emailId: id,
        action: parsed.data.action,
        finalReply: parsed.data.final_reply,
        qualityOk: parsed.data.quality_ok,
        note: parsed.data.note,
        teachTask1: parsed.data.teach_task1,
      });
      res.json(result);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Feedback error";
      const code = msg.includes("not found") ? 404 : 400;
      res.status(code).json({ error: msg });
    }
  });

  app.get("/autonomy", (_req: Request, res: Response) => {
    res.json({
      streak_threshold: deps.config.autonomyStreakThreshold,
      categories: deps.db.listAutonomy(),
    });
  });

  app.post(
    "/autonomy/:category/quality-drop",
    (req: Request, res: Response) => {
      const category = String(req.params.category) as EmailCategory;
      if (!EMAIL_CATEGORIES.includes(category)) {
        res.status(400).json({
          error: `Invalid category. Expected one of: ${EMAIL_CATEGORIES.join(", ")}`,
        });
        return;
      }
      const parsed = QualityDropSchema.safeParse(req.body ?? {});
      if (!parsed.success) {
        res.status(400).json({ error: "Invalid payload" });
        return;
      }
      try {
        const result = service.reportQualityDrop({
          category,
          emailId: parsed.data.email_id,
          reason: parsed.data.reason,
        });
        res.json(result);
      } catch (err) {
        res.status(400).json({
          error: err instanceof Error ? err.message : "Failed to record drop",
        });
      }
    }
  );

  return app;
}
