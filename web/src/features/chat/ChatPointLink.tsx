import { useState, type ReactNode } from "react";
import { Link } from "react-router";
import { decisionWindow, idsUpTo, promptUpTo, type Reply } from "./conversation";
import { rememberChatPoint } from "../explore/chatPoint";

/** The address carries a reference. The actual conversation stays in this tab's memory. */
export function ChatPointLink({ runId, checkpoint, reply, index, panel, children, confirmed = false, className }: {
  runId: string; checkpoint: number; reply: Reply; index: number;
  panel: "attention" | "walkthrough" | "step"; children: ReactNode; confirmed?: boolean; className?: string;
}) {
  const [key] = useState(() => Array.from(crypto.getRandomValues(new Uint32Array(4)), word => word.toString(16).padStart(8, "0")).join(""));
  const search = new URLSearchParams({ run: runId, step: String(checkpoint), panel, chat: key });
  return <Link className={className} to={`/explore?${search}`} onClick={() => {
    const continuing = panel === "step";
    const ids = continuing ? idsUpTo(reply, index) : decisionWindow(reply, index);
    const retained = ids && reply.context ? ids.slice(-reply.context.window) : ids;
    rememberChatPoint(key, { run: runId, step: checkpoint, ids: retained,
      text: continuing && (!ids || !reply.generation?.revision) ? promptUpTo(reply, index) : null, confirmed, revision: reply.generation?.revision ?? null });
  }}>{children}</Link>;
}
