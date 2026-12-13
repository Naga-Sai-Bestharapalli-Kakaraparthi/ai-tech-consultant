/**
 * Entrypoint for Task 2: Inbox Agent (port 8002).
 */

import { createApp } from "./app.js";
import { getConfig } from "./config.js";
import { Task2Database } from "./db.js";
import { RateLimitedLLMClient } from "./llm.js";
import { HttpTask1Client } from "./task1Client.js";

const config = getConfig();
const db = new Task2Database(config.dbPath);
const llm = new RateLimitedLLMClient(config);
const task1 = new HttpTask1Client(config.task1Url, config.llmTimeoutMs);

const app = createApp({ config, db, llm, task1 });

const server = app.listen(config.port, "127.0.0.1", () => {
  console.log(
    `Task 2 (Inbox Agent) listening on http://127.0.0.1:${config.port}`
  );
});

function shutdown(): void {
  server.close(() => {
    db.close();
    process.exit(0);
  });
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
