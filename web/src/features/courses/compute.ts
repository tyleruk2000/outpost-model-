/**
 * Computed answers: asked of the lab at run time (the person's own tokeniser and run), so
 * they are never stale typed-in numbers. Each says what it needs when the lab lacks it.
 */
import { useQuery } from "@tanstack/react-query";
import type { Compute } from "../../content/courses/types";
import { contextLength, encode, TOKENISER_TYPES, type CourseLab } from "./labData";

export type Need = "tokeniser" | "run";

export function needOf(compute: Compute): Need {
  return compute.kind === "context-length" ? "run" : "tokeniser";
}

export async function computeAnswer(compute: Compute, lab: CourseLab, signal?: AbortSignal): Promise<{ value: number; source: string }> {
  const { tokeniser, run } = lab;
  if (needOf(compute) === "run") {
    if (!run) throw new Error("missing run");
    return { value: contextLength(run), source: `your newest run (${run.step.toLocaleString("en-GB")} updates)` };
  }
  if (!tokeniser) throw new Error("missing tokeniser");
  const source = `your ${TOKENISER_TYPES[tokeniser.type] ?? tokeniser.type} tokeniser with a vocabulary of ${tokeniser.vocab_size.toLocaleString("en-GB")}`;
  switch (compute.kind) {
    case "ln-v": return { value: Math.log(tokeniser.vocab_size), source };
    case "uniform": return { value: 1 / tokeniser.vocab_size, source };
    case "token-count": return { value: (await encode(tokeniser, compute.text, signal)).tokens.length, source };
    case "token-id": {
      const tokens = (await encode(tokeniser, compute.text, signal)).tokens;
      if (tokens.length !== 1) throw new Error(`Your tokeniser cuts “${compute.text}” into ${tokens.length} tokens, so it has no single ID.`);
      return { value: tokens[0]!.id, source };
    }
    default: throw new Error("unknown computation");
  }
}

/** The computed answer, read once the lab's lists have loaded. */
export function useComputed(compute: Compute | undefined, lab: CourseLab | undefined) {
  const need = compute ? needOf(compute) : undefined;
  const has = !!lab && !!need && !!lab[need];
  const query = useQuery({
    queryKey: ["courses", "computed", compute, lab?.tokeniser?.id, lab?.run?.id] as const,
    queryFn: ({ signal }) => computeAnswer(compute!, lab!, signal),
    enabled: !!compute && has,
    staleTime: Infinity,
    retry: false,
  });
  return { query, missing: !!compute && !!lab && !has ? need : undefined };
}

/** A typed answer as a number: "0.0033", "1/300", "1,024" and "5.7" are all read. */
export function parseNumber(text: string): number | null {
  const clean = text.trim().replace(/,(?=\d{3}(\D|$))/g, "").replace(/\s+/g, "");
  if (!clean) return null;
  const fraction = clean.match(/^(-?\d+(?:\.\d+)?)\/(\d+(?:\.\d+)?)$/);
  if (fraction) return Number(fraction[2]) === 0 ? null : Number(fraction[1]) / Number(fraction[2]);
  return /^-?(\d+\.?\d*|\.\d+)(e-?\d+)?$/i.test(clean) ? Number(clean) : null;
}

/** A number as an answer is shown: whole numbers as they are, others to four significant figures. */
export function formatAnswer(value: number): string {
  if (Number.isInteger(value)) return value.toLocaleString("en-GB");
  return Number(value.toPrecision(4)).toString();
}
