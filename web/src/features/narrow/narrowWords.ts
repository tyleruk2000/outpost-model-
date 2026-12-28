/**
 * The narrow-model screen's names for the server's arms (`server/modellab/narrow/scoring.py`
 * `Arms.names`: rule, counted-<split>, held-<split>-<seed>, free-<split>-<seed>), and the
 * server's interval when it may be shown. Pure functions, tested in `narrowWords.test.ts`.
 */
import type { Rate } from "../../components/passRateStats";
import type { SentInterval } from "../../components/passRateWords";

const SPLITS: Record<string, string> = { new: "new words", known: "known words" };
const MODES: Record<string, string> = { counted: "Counted corrector", held: "GPT held to the list", free: "GPT free" };

/** "held-new-0" → "GPT held to the list, new words, seed 0"; "held-new" (over the seeds) → "GPT held to the list, new words". */
export function armName(arm: string): string {
  if (arm === "rule") return "The rule";
  const [mode, split, seed] = arm.split("-");
  const named = MODES[mode ?? ""];
  if (!named || !split || !SPLITS[split]) return arm;
  return seed === undefined ? `${named}, ${SPLITS[split]}` : `${named}, ${SPLITS[split]}, seed ${seed}`;
}

/** The same name to follow other words: "the counted corrector, new words", "the GPT held to the list, ...". */
export function armNameAfter(arm: string): string {
  const name = armName(arm);
  if (name.startsWith("GPT")) return `the ${name}`;
  if (name.startsWith("Counted")) return `the ${name.charAt(0).toLowerCase()}${name.slice(1)}`;
  return name.charAt(0).toLowerCase() + name.slice(1);
}

/** The server's interval, for `PassRate`, when it sent ends. */
export function sent(rate: Rate & { method?: string }): SentInterval | undefined {
  return rate.shown && rate.low !== null && rate.high !== null ? { low: rate.low, high: rate.high, method: rate.method ?? "wilson" } : undefined;
}

/**
 * A conclusion of the pass rule, in the words `server/modellab/narrow/evaluate.py` CONCLUSIONS
 * fixed before the read (narrowWords.test.ts reads that file and checks they agree).
 */
export const CONCLUSIONS = {
  better: "{arm} was better than the rule on this test, by the rule written before the read.",
  worse: "{arm} was worse than the rule on this test, by the rule written before the read.",
  "not shown": "{arm} was not shown to be better than the rule on this test.",
} as const;

export function conclusionWords(conclusion: keyof typeof CONCLUSIONS, arm: string): string {
  return CONCLUSIONS[conclusion].replace("{arm}", armName(arm));
}
