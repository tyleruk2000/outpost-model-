/** Plain words for an agent that sleeps: crash points, how a wake began and ended, a message's state. */
import type { CrashPoint, MailboxMessage, Wake } from "./actorApi";

/** Where a wake's process sends itself SIGKILL, on a turn's first attempt only (server: actor_turn.POINTS). */
export const CRASH_WORDS: Record<CrashPoint, string> = {
  "call:1": "After model call 1 is journalled",
  "call:2": "After model call 2 is journalled",
  effect_key: "After the noticeboard key is recorded, before the line is written",
  effect_done: "After the line is written, before the journal records it",
};

export const TRIGGER_WORDS: Record<Wake["trigger"], string> = {
  message: "Send and wake", timer: "Deliver due timers", wake: "Wake the agent (or Wake to carry on)",
};

const signal = (wake: Wake) => wake.signal != null ? `signal ${wake.signal}${wake.signal_name ? ` (${wake.signal_name})` : ""}` : "a signal";

/** How one wake ended, in the words the lab may claim: the signal that ended it and which point was chosen, never that it died there. */
export function endedWords(wake: Wake, { recorded = false }: { recorded?: boolean } = {}): string {
  switch (wake.outcome) {
    case null: case undefined: return "Awake now";
    case "slept": return "Went back to sleep: its process finished the mailbox and exited by itself";
    case "crashed": return `Ended by ${signal(wake)}${wake.crash_at ? `. ${recorded ? "The crash point chosen was" : "You chose the crash point"} “${CRASH_WORDS[wake.crash_at]}”`
      : ". No crash point was chosen: something outside the lab ended it"}`;
    case "stopped": return `Stopped: ended by ${signal(wake)} after a stop from the lab (Stop the process now, or the agents lab’s Stop)`;
    case "locked": return "Refused: another process held this agent’s lock, so this process touched nothing";
    case "orphaned": return "Ended itself: the lab that started it had stopped";
    case "failed": return `Failed: ${wake.error?.message ?? "the wake did not finish"}`;
    case "ended_with_lab": return wake.ended_at ? "Ended when the lab stopped: the lab ended its process as it stopped"
      : "Ended when the lab stopped: when its process ended is not known";
  }
}

export function messageWords(m: MailboxMessage): string {
  switch (m.status) {
    case "waiting": return "Waiting";
    case "open": return `Unfinished: turn ${m.turn}, attempt ${m.attempt} did not finish`;
    case "handled": return `Handled in turn ${m.turn}${m.attempt && m.attempt > 1 ? `, attempt ${m.attempt}` : ""}`;
    case "failed": return `Failed in turn ${m.turn}: ${m.detail || m.ended || "no reason recorded"}`;
    case "discarded": return `Discarded: ${m.detail || "by you"}`;
  }
}
