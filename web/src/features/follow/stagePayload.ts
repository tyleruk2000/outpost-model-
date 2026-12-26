import { formatValue } from "../../components/chart";
import { formatCount, formatProbability, windowStart } from "../../components/format";
import { partNumber } from "../../components/partNumbers";
import { visibleText } from "../../components/TokenStrip";
import { typeLabel } from "../../api/tokeniserQueries";
import type { Piece } from "../microscope/prompt/promptApi";
import { pieceName } from "../learning/TrainingExample";
import type { Lesson } from "./session";
import { shortId } from "../../components/recordNames";

/**
 * What goes into one stage and what comes out, for the selected example: every value is
 * read from the lesson's verified inputs, its calculated prediction or its captured update.
 * Where the value needs an action first, `missing` names that action instead of a number.
 */
export type Payload = { text: string } | { missing: string };
export type StagePayload = { input: Payload; operation: string; output: Payload };

const CALCULATE_ANY = "Calculate this prediction or capture an update to read it";
const CAPTURE_ANY = "Capture one isolated update to record it";
// A save that cannot make a capture (a final step, a weights-only file, a model over the debugger's
// limits) offers no capture button, so its strip names only what can be done; the note below says why.
const CALCULATE_ONLY = "Calculate this prediction to read it";
const CAPTURE_BLOCKED = "Needs a captured update, which this save cannot make: see the note below";

const shown = (text: string): Payload => ({ text });
const missing = (why: string): Payload => ({ missing: why });

/** A piece as it reads in a sentence, in the shared `pieceName` words: quoted text, or a space or line break in words. */
function said(piece: Piece | undefined) {
  return piece ? pieceName(piece) : "";
}

/** The first few numbers of a vector, with how many there are in all. */
function firstNumbers(values: readonly number[], total: number, count = 3) {
  const head = values.slice(0, count).map(formatValue).join(", ");
  return `${head}${total > count ? ", …" : ""}`;
}

function excerpt(text: string, limit = 48) {
  const characters = Array.from(visibleText(text));
  return characters.length <= limit ? characters.join("") : `${characters.slice(0, limit - 1).join("")}…`;
}

export function stagePayload(lesson: Lesson, stage: number, datasetName?: string, captureUnavailable?: string | null): StagePayload {
  const CALCULATE = captureUnavailable ? CALCULATE_ONLY : CALCULATE_ANY;
  const CAPTURE = captureUnavailable ? CAPTURE_BLOCKED : CAPTURE_ANY;
  const { targets, observation, capture, prompt, position } = lesson;
  const model = observation.manifest;
  const build = model.architecture;
  const type = targets.tokeniser.type;
  const row = targets.rows[lesson.row]!;
  const piece = row.pieces[position];
  const inputId = row.inputs[position]!;
  const targetId = row.targets[position]!;
  const answer = row.pieces[position + 1];
  const record = capture?.record;
  const evaluation = prompt?.primary.evidence.kind === "prediction" ? prompt.primary.evidence : undefined;
  const prediction = record?.prediction ?? (evaluation ? { ...evaluation, target: targetId, target_probability: evaluation.probabilities[targetId]! } : undefined);
  const dataset = targets.dataset ? `${datasetName ? `“${datasetName}”` : "Dataset"} (${shortId(targets.dataset.id, "dataset")})` : "Dataset identity unavailable";
  const start = row.stream_start;
  const token = `ID ${formatCount(inputId)} (${said(piece)})`;
  const expected = `ID ${formatCount(targetId)} (${said(answer)})`;
  // An ID named from the window's own pieces, or from a calculated prediction's top candidates,
  // which carry their pieces; the stage below names the rest from the verified vocabulary.
  const named = (id: number) => {
    const known = row.pieces.find(entry => entry.id === id) ?? evaluation?.top.find(entry => entry.id === id);
    return `ID ${formatCount(id)}${known ? ` (${said(known)})` : ""}`;
  };
  const where = start == null ? "" : `; ${windowStart(start)}`;
  switch (stage) {
    case 0: return {
      input: shown(dataset),
      operation: "Read the prepared text this run trained on",
      output: shown(`“${excerpt(row.decoded_text)}”${where}`),
    };
    case 1: return {
      input: shown(`${dataset}, its saved preparation rules`),
      operation: "Split into practice text and held-back text",
      output: shown(targets.stream_tokens == null || start == null
        ? `Training split; ${row.batch_row == null ? "this window" : `batch row ${partNumber(row.batch_row)}`} comes from it`
        : `Training split of ${formatCount(targets.stream_tokens)} tokens; ${windowStart(start)}`),
    };
    case 2: return {
      input: shown(`Saved ${typeLabel(type).toLowerCase()} tokeniser (${shortId(targets.tokeniser.id, "tokeniser")})`),
      operation: "Each recognised token has one fixed ID",
      output: shown(`${formatCount(build.vocab_size)} entries; this window uses ${formatCount(new Set(row.ids).size)} of them`),
    };
    case 3: {
      const first = row.pieces.slice(0, 4);
      return {
        input: shown(first.map(entry => said(entry)).join(" ") + (row.pieces.length > 4 ? " …" : "")),
        operation: "Look up each token in the saved vocabulary",
        output: shown(`${first.map(entry => entry.id).join(", ")}${row.ids.length > 4 ? ", …" : ""} (${formatCount(row.ids.length)} IDs)`),
      };
    }
    case 4: return {
      input: shown(`${formatCount(row.ids.length)} IDs from the window`),
      operation: "Pair each ID with the ID that follows it",
      output: shown(`${formatCount(row.inputs.length)} questions; position ${partNumber(position)}: ${token} → expected ${expected}`),
    };
    case 5: return {
      input: shown(`${formatCount(build.vocab_size)} vocabulary entries, ${formatCount(build.n_layer)} ${build.n_layer === 1 ? "block" : "blocks"}, ${formatCount(build.n_embd)} features`),
      operation: `Create the arrays${model.step === 0 ? " (saved step 0 is the starting state)" : ""}`,
      output: shown(`${formatCount(build.parameter_count)} parameters, saved at step ${formatCount(model.step)}`),
    };
    case 6: {
      const values = record?.embedding.token_values ?? prompt?.primary.embedding.token;
      return {
        input: shown(token),
        operation: `Select row ${formatCount(inputId)} of the token table`,
        output: values ? shown(`${formatCount(build.n_embd)} numbers: ${firstNumbers(values, build.n_embd)}`) : missing(CALCULATE),
      };
    }
    case 7: {
      const tokenRow = record?.embedding.token_values ?? prompt?.primary.embedding.token;
      const positionRow = record ? record.embedding.position_values : prompt?.primary.embedding.position;
      const combined = record?.embedding.before_dropout ?? prompt?.primary.embedding.combined;
      if (!build.use_position) return {
        input: tokenRow ? shown(`Token row: ${firstNumbers(tokenRow, build.n_embd)}`) : missing(CALCULATE),
        operation: "No position table in this model: nothing is added",
        output: tokenRow ? shown(`The same row: ${firstNumbers(tokenRow, build.n_embd)}`) : missing(CALCULATE),
      };
      return {
        input: tokenRow && positionRow ? shown(`Token row ${firstNumbers(tokenRow, build.n_embd)} and position row ${partNumber(position)}: ${firstNumbers(positionRow, build.n_embd)}`) : missing(CALCULATE),
        operation: "Add the two rows number by number",
        output: combined ? shown(`Sum: ${firstNumbers(combined, build.n_embd)}`) : missing(CALCULATE),
      };
    }
    case 8: return {
      input: shown(`${formatCount(row.inputs.length)} vectors of ${formatCount(build.n_embd)} numbers`),
      operation: `${formatCount(build.n_layer)} Transformer ${build.n_layer === 1 ? "block" : "blocks"} in turn`,
      output: record ? shown(`Block ${partNumber(record.probe.layer)} output at position ${partNumber(record.probe.position)}: ${firstNumbers(record.forward.residual_out, build.n_embd)}`) : missing(CAPTURE),
    };
    case 9: {
      const weights = record?.arithmetic?.probabilities;
      // Masked positions carry a weight of 0; the mixing weights that add up to 1 are the visible ones.
      const visibleWeights = record?.arithmetic ? weights!.filter((_, at) => !record.arithmetic!.excluded[at]) : undefined;
      const visible = visibleWeights?.length;
      return {
        input: visible !== undefined ? shown(`Position ${partNumber(record!.probe.position)} compared with ${formatCount(visible)} visible ${visible === 1 ? "position" : "positions"}`) : missing(CAPTURE),
        operation: `Softmax of scaled query-key scores, head ${partNumber(record?.probe.head ?? lesson.head)}`,
        output: weights ? shown(`Mixing weights over the visible positions: ${firstNumbers(visibleWeights!, visibleWeights!.length, 4)}`) : missing(CAPTURE),
      };
    }
    case 10: {
      const best = prediction && bestOf(prediction.logits);
      return {
        input: prediction ? shown(`Final vector at position ${partNumber(position)}`) : missing(CALCULATE),
        operation: "Multiply by the output table",
        output: prediction && best !== undefined ? shown(`${formatCount(prediction.logits.length)} scores; highest ${named(best)} at ${formatValue(prediction.logits[best]!)}, expected ${expected} at ${formatValue(prediction.logits[targetId]!)}`) : missing(CALCULATE),
      };
    }
    case 11: {
      const best = prediction && bestOf(prediction.probabilities);
      return {
        input: prediction ? shown(`${formatCount(prediction.logits.length)} scores`) : missing(CALCULATE),
        operation: "Softmax: exponentiate, then divide by the sum",
        output: prediction && best !== undefined ? shown(`Expected ${expected}: ${formatProbability(prediction.target_probability)}; most likely ${named(best)}: ${formatProbability(prediction.probabilities[best]!)}`) : missing(CALCULATE),
      };
    }
    case 12: return {
      input: prediction ? shown(`Chance of ${expected}: ${formatProbability(prediction.target_probability)}`) : missing(CALCULATE),
      operation: "Loss = −ln(chance)",
      output: prediction ? shown(`${formatValue(record?.loss.per_position[record.probe.batch_row]?.[record.probe.position] ?? -Math.log(prediction.target_probability))} nats here${record ? `; batch mean ${formatValue(record.loss.mean_nats)} nats` : ""}`) : missing(CALCULATE),
    };
    case 13: return {
      input: record ? shown(`Batch loss ${formatValue(record.loss.mean_nats)} nats`) : missing(CAPTURE),
      operation: "Backpropagate through the recorded operations",
      output: record ? shown(`Gradient size ${formatValue(record.gradient.norm_before)}${record.gradient.clipped ? `, clipped to ${formatValue(record.gradient.limit)}` : ""}${record.gradient.after?.[0] !== undefined ? `; selected weight’s gradient ${formatValue(record.gradient.after[0])}` : ""}`) : missing(CAPTURE),
    };
    case 14: return {
      input: record ? shown(`${record.probe.name} row ${formatCount(record.probe.row)}, column ${formatCount(record.probe.column)}: ${formatValue(record.weights.before[0]!)}; learning rate ${formatValue(record.optimiser.learning_rate)}`) : missing(CAPTURE),
      operation: "AdamW step on a temporary copy",
      output: record ? shown(`The same weight: ${formatValue(record.weights.after[0]!)}`) : missing(CAPTURE),
    };
    case 15: return {
      input: record ? shown(`${formatCount(record.weights.before.length)} recorded cells of ${record.probe.name}`) : missing(CAPTURE),
      operation: "Subtract each old value from its new value",
      output: record ? shown(`${formatCount(record.weights.changed_cells)} changed; largest change ${formatValue(record.weights.maximum_absolute_change)}`) : missing(CAPTURE),
    };
    case 16: return {
      input: record ? shown(`The same ${formatCount(record.loss.positions)} positions, updated copy`) : missing(CAPTURE),
      operation: "Evaluate again without updating",
      output: record ? shown(`Batch loss ${formatValue(record.loss.mean_nats)} → ${formatValue(record.evaluation.mean_nats)} nats; expected token ${formatProbability(record.prediction.target_probability)} → ${formatProbability(record.evaluation.prediction.target_probability)}`) : missing(CAPTURE),
    };
    default: {
      const steps = lesson.generation?.steps;
      return {
        input: shown(`${formatCount(row.inputs.length)} input IDs, saved step ${formatCount(model.step)}`),
        operation: "Choose the highest-chance token, append it, repeat",
        output: steps ? shown(steps.map(decision => said(decision.token)).join(" then ")) : missing("Choose Generate three tokens to fill this in"),
      };
    }
  }
}

function bestOf(values: readonly number[]) {
  let best: number | undefined;
  values.forEach((value, index) => { if (best === undefined || value > values[best]!) best = index; });
  return best;
}
