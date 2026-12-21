/**
 * Computed answers: asked of the lab at run time (the person's own tokeniser and run), so
 * they are never stale typed-in numbers. Each says what it needs when the lab lacks it.
 */
import { useQuery } from "@tanstack/react-query";
import type { Compute } from "../../content/courses/types";
import { allTokens, contextLength, encode, runMetrics, TOKENISER_TYPES, type CourseLab } from "./labData";
import { lowestValidation } from "./overfitRecording";
import { schedulePoints } from "./widgets/Schedule";
import { formatLearningRate } from "../../components/format";
import { lossAnswer, trainingRun } from "./runLosses";
import { agentElement } from "./assistantReveals";
import { readLessonTree, treeSource } from "./widgets/LessonTree";
import { findSearch } from "./assistantData";
import { idfOf, idfWord } from "./widgets/WordScores";

/** Computations read from the newest run rather than the tokeniser. */
const RUN_KINDS = new Set<Compute["kind"]>(["context-length", "ln-v-minus-val", "val-train-gap", "chance-from-val", "out-of-window", "embedding-width", "lr-peak-step", "batch-predictions", "vocab-size"]);

export type Need = "tokeniser" | "run";

/** What of the person's own lab a computation reads; null for one read from the lab's own authored material. */
export function needOf(compute: Compute): Need | null {
  if (compute.kind === "agent-element" || compute.kind === "recorded-lowest-val" || compute.kind === "adapter-numbers" || compute.kind === "bm25-idf") return null;
  return RUN_KINDS.has(compute.kind) ? "run" : "tokeniser";
}

export async function computeAnswer(compute: Compute, lab: CourseLab, signal?: AbortSignal): Promise<{ value: number; source: string }> {
  const { tokeniser, run } = lab;
  if (compute.kind === "agent-element") return agentElement(compute.page, compute.text, signal);
  if (compute.kind === "recorded-lowest-val") return { value: lowestValidation(), source: "the recorded overfitting run" };
  if (compute.kind === "bm25-idf") {
    const found = await findSearch(compute.question, signal);
    const word = found ? idfWord(found.search, found.snapshot) : null;
    if (!found || !word) throw new Error(found ? "Your snapshot's passages hold no words." : `You have no saved word search for “${compute.question}” yet. Go back to the step that makes it, then come back.`);
    return { value: idfOf(word.passages, word.document_frequency), source: `“${word.term}”, in ${word.document_frequency} of the ${word.passages} passages of ${word.fromQuestion ? "your saved search" : "your snapshot"}` };
  }
  if (compute.kind === "adapter-numbers") {
    const lesson = await readLessonTree(signal);
    const [outputs, inputs] = lesson.tree.layer.shape;
    return { value: lesson.tree.recipe.rank * (outputs + inputs), // Fill ends the source with its own full stop.
    source: `${lesson.tree.layer.name}, ${outputs} × ${inputs}, rank ${lesson.tree.recipe.rank}. ${treeSource(lesson).replace(/\.$/, "")}` };
  }
  if (needOf(compute) === "run") {
    if (!run) throw new Error("missing run");
    const source = `your newest run (${run.step.toLocaleString("en-GB")} updates)`;
    if (compute.kind === "context-length") return { value: contextLength(run), source };
    if (compute.kind === "embedding-width") return { value: Number(run.config.n_embd), source };
    if (compute.kind === "out-of-window") {
      const total = (await allTokens(run, compute.text, signal)).tokens.length;
      return { value: Math.max(0, total - contextLength(run)), source: `${source}: the text is ${total.toLocaleString("en-GB")} tokens and its context ${contextLength(run).toLocaleString("en-GB")}` };
    }
    if (compute.kind === "vocab-size") {
      // One chance per entry of the model's own tokeniser: another tokeniser's V would be another model's count.
      if (!tokeniser || tokeniser.id !== run.config.tokeniser_id) throw new Error("Your newest model's own tokeniser is not in the lab, so its vocabulary cannot be read.");
      return { value: tokeniser.vocab_size, source: `${source}, which reads your ${TOKENISER_TYPES[tokeniser.type] ?? tokeniser.type} tokeniser with a vocabulary of ${tokeniser.vocab_size.toLocaleString("en-GB")}` };
    }
    if (compute.kind === "batch-predictions") {
      const trained = trainingRun(lab)!;
      const batch = Number(trained.config.batch_size), context = contextLength(trained);
      if (!Number.isInteger(batch) || batch < 1) throw new Error("Your run does not record its batch size.");
      return { value: batch * context, source: `your newest run trained from scratch: batches of ${batch.toLocaleString("en-GB")} windows of ${context.toLocaleString("en-GB")} tokens` };
    }
    if (compute.kind === "lr-peak-step") {
      const trained = trainingRun(lab)!;
      const { peak } = schedulePoints((await runMetrics(trained, signal)).steps);
      if (!peak) throw new Error("Your run has recorded no update yet.");
      return { value: peak.step, source: `your newest run trained from scratch: its learning rate was highest, ${formatLearningRate(peak.lr)}, at update ${peak.step.toLocaleString("en-GB")}` };
    }
    return lossAnswer(compute, lab, trainingRun(lab)!, signal);
  }
  if (!tokeniser) throw new Error("missing tokeniser");
  const source = `your ${TOKENISER_TYPES[tokeniser.type] ?? tokeniser.type} tokeniser with a vocabulary of ${tokeniser.vocab_size.toLocaleString("en-GB")}`;
  switch (compute.kind) {
    case "ln-v": return { value: Math.log(tokeniser.vocab_size), source };
    case "uniform": return { value: 1 / tokeniser.vocab_size, source };
    case "largest-id": return { value: tokeniser.vocab_size - 1, source };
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
  const has = !!lab && need !== undefined && (need === null || !!lab[need]);
  const query = useQuery({
    queryKey: ["courses", "computed", compute, lab?.tokeniser?.id, lab?.run?.id, lab?.run?.step] as const,
    queryFn: ({ signal }) => computeAnswer(compute!, lab!, signal),
    enabled: !!compute && has,
    staleTime: Infinity,
    retry: false,
  });
  return { query, missing: !!compute && !!lab && !has && need ? need : undefined };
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
