import type { ReactNode } from "react";
import { Link } from "react-router";
import { visibleText } from "../../components/TokenStrip";
import { formatCount } from "../../components/format";
import { typeLabel } from "../../api/tokeniserQueries";
import { lessons } from "./lessons";
import type { ModelManifest } from "./modelState";
import { microscopeSearch, type StageId } from "./paths";
import type { Piece, PromptObservation } from "./prompt/promptApi";
import { partNumber } from "../../components/partNumbers";

interface Chip { value: ReactNode; caption: string; current?: boolean; bar?: number }

const compact = (value: number) => Number(value.toPrecision(5)).toString();
const percent = (value: number) => `${Number((value * 100).toPrecision(3))}%`;
const quoted = (piece: Piece) => `“${visibleText(piece.text)}”`;
/** The first few numbers of a row, with a minus sign rather than a hyphen. */
function firstNumbers(values: readonly number[], count = 2): string {
  const shown = values.slice(0, count).map(value => compact(value).replace("-", "−")).join(", ");
  return values.length > count ? `${shown}, …` : shown;
}
/** Up to `limit` pieces around the selected one, so a long input still fits. */
function around(pieces: Piece[], position: number, limit = 9) {
  const start = Math.max(0, Math.min(position - Math.floor(limit / 2), pieces.length - limit));
  return pieces.slice(start, start + limit).map((piece, index) => ({ piece, position: start + index }));
}

/**
 * One stage of the route drawn with this save's own numbers: the selected prompt piece's values when a
 * prompt has been calculated (inspect/model_prompt_forward.py), otherwise the save's recorded build and
 * settings. Nothing here runs a new calculation.
 */
function stageChips(stage: StageId, m: ModelManifest, prompt?: PromptObservation): { chips: Chip[]; note?: ReactNode } {
  const arch = m.architecture, settings = m.settings;
  const input = prompt?.input;
  const piece = input?.pieces[input.position];
  const evidence = prompt?.primary.evidence;
  switch (stage) {
    case "text":
      return input ? {
        chips: [{ value: <code>{visibleText(input.pieces.map(item => item.text).join(""))}</code>,
          caption: input.total > input.ids.length
            ? `the last ${formatCount(input.ids.length)} of your text's ${formatCount(input.total)} tokens`
            : `your text, ${formatCount(input.ids.length)} ${input.ids.length === 1 ? "token" : "tokens"}` }],
        note: "Training reads windows of the training split instead. Your text is only read, never trained on.",
      } : { chips: [
        { value: formatCount(settings.batch_size), caption: "windows of training text per update" },
        { value: formatCount(arch.block_size), caption: "tokens per window" },
        { value: formatCount(settings.steps), caption: "updates in the run's plan" },
      ] };
    case "tokeniser":
      return input ? {
        chips: around(input.pieces, input.position).map(item => ({ value: <code>{visibleText(item.piece.text)}</code>,
          caption: `position ${item.position}`, current: item.position === input.position })),
        // A long input keeps only its last pieces (inspect/model_prompt_forward.py, take_suffix): `total` counts them all.
        note: input.total > input.ids.length
          ? `The ${typeLabel(m.tokeniser.type).toLowerCase()} tokeniser cut your text into ${formatCount(input.total)} tokens. The model reads the last ${formatCount(input.ids.length)}, numbered from 0.`
          : `The ${typeLabel(m.tokeniser.type).toLowerCase()} tokeniser cut your text into ${formatCount(input.ids.length)} tokens, counted from 0.`,
      } : { chips: [{ value: formatCount(arch.vocab_size), caption: `tokens in the ${typeLabel(m.tokeniser.type).toLowerCase()} tokeniser's vocabulary` }] };
    case "ids":
      return input ? {
        chips: around(input.pieces, input.position).map(item => ({ value: String(item.piece.id), caption: quoted(item.piece),
          current: item.position === input.position })),
        note: `Every token has a fixed ID from 0 to ${formatCount(arch.vocab_size - 1)}.`,
      } : { chips: [
        { value: `0–${formatCount(arch.vocab_size - 1)}`, caption: "the possible IDs" },
        { value: formatCount(arch.block_size), caption: "IDs per input, at most" },
      ] };
    case "embeddings": {
      if (piece && prompt) {
        const { token, position, combined } = prompt.primary.embedding;
        return { chips: [
          { value: `ID ${piece.id}`, caption: quoted(piece) },
          { value: `row ${piece.id}`, caption: `of the ${formatCount(arch.vocab_size)} × ${formatCount(arch.n_embd)} token table` },
          { value: firstNumbers(token), caption: "its token row" },
          ...(position ? [{ value: firstNumbers(position), caption: `plus the row for position ${input!.position}` }] : []),
          { value: firstNumbers(combined), caption: "what enters the first block" },
        ] };
      }
      return { chips: [
        { value: `${formatCount(arch.vocab_size)} × ${formatCount(arch.n_embd)}`, caption: `token table: one row of ${formatCount(arch.n_embd)} numbers per ID` },
        ...(arch.use_position ? [{ value: `${formatCount(arch.block_size)} × ${formatCount(arch.n_embd)}`, caption: "position table: one row per position" }] : []),
      ] };
    }
    case "layers": {
      const rows = input ? formatCount(input.ids.length) : `up to ${formatCount(arch.block_size)}`;
      const attention = evidence?.kind === "attention" && input ? (() => {
        const row = evidence.weights[input.position] ?? [];
        const key = row.reduce((best, value, index) => value > row[best]! ? index : best, 0);
        const keyPiece = input.pieces[key];
        return keyPiece && row.length ? <>In layer {partNumber(evidence.layer)}, head {partNumber(evidence.head)}, position {partNumber(input.position)} put its
          largest attention weight, {compact(row[key]!)}, on position {partNumber(key)} ({quoted(keyPiece)}).</> : undefined;
      })() : undefined;
      return { chips: [
        { value: `${rows} × ${formatCount(arch.n_embd)}`, caption: "numbers in: one row per position" },
        { value: `${formatCount(arch.n_layer)} ${arch.n_layer === 1 ? "block" : "blocks"}`, caption: `${formatCount(arch.n_head)} attention ${arch.n_head === 1 ? "head" : "heads"} each` },
        { value: `${rows} × ${formatCount(arch.n_embd)}`, caption: "new numbers out" },
      ], note: attention };
    }
    case "predictions":
      if (evidence?.kind === "prediction" && piece && input) {
        return {
          chips: evidence.top.slice(0, 3).map(item => ({ value: <code>{visibleText(item.text)}</code>,
            caption: `${percent(evidence.probabilities[item.id] ?? 0)} chance`, bar: evidence.probabilities[item.id] ?? 0 })),
          note: `The model's top guesses for the token after ${quoted(piece)} at position ${input.position}.`,
        };
      }
      return {
        chips: [
          { value: formatCount(arch.vocab_size), caption: "scores per position, one per ID" },
          { value: "softmax", caption: "turns them into chances that add up to 1" },
        ],
        note: input ? "Choose “Next-token prediction” in the Prompt inspector to see these chances for your text." : undefined,
      };
    case "loss": {
      if (evidence?.kind === "prediction" && input) {
        const next = input.pieces[input.position + 1];
        if (!next) return { chips: [], note: `Position ${input.position} is the last token of your text, so there is no real next token to score.` };
        const chance = evidence.probabilities[next.id] ?? 0;
        return { chips: [
          { value: quoted(next), caption: "the real next token" },
          { value: compact(chance), caption: "the chance it got" },
          { value: chance > 0 ? `${compact(-Math.log(chance))} nats` : "unbounded", caption: `−ln(${compact(chance)}), its loss` },
        ], note: "Training averages this over every position of every window in a batch." };
      }
      return { chips: [
        { value: `${formatCount(settings.batch_size)} × ${formatCount(arch.block_size)}`, caption: "guesses scored per update" },
        { value: "1", caption: "average loss from them" },
      ] };
    }
    case "gradients":
      return { chips: [
        { value: formatCount(arch.parameter_count), caption: "learned numbers (parameters)" },
        { value: "1 each", caption: "gradient per parameter, per update" },
      ], note: input ? "Your text only reads the weights, so it makes no gradients. The Training debugger records them for one real update." : undefined };
    case "update":
      return { chips: [
        { value: String(settings.learning_rate), caption: "base learning rate" },
        { value: "AdamW", caption: "the optimiser" },
        { value: `${formatCount(m.step)} of ${formatCount(settings.steps)}`, caption: "updates done at this save" },
      ] };
  }
}

export function StageExample({ stage, manifest, prompt }: { stage: StageId; manifest: ModelManifest; prompt?: PromptObservation }) {
  const { chips, note } = stageChips(stage, manifest, prompt);
  const title = `${lessons[stage].title} in this save`;
  const promptPath = `/microscope?${microscopeSearch({ runId: manifest.run_id, step: manifest.step, format: manifest.format, view: "prompt" })}`;
  return <section className="stage-example" aria-label={title}>
    <h3>{title}</h3>
    {chips.length > 0 && <ol className="stage-example__chips" aria-label={title}>
      {chips.map((chip, index) => <li key={index} className="stage-example__chip selectable-card" aria-current={chip.current ? "true" : undefined}>
        <strong>{chip.value}</strong>
        {chip.bar !== undefined && <span className="stage-example__bar" aria-hidden="true"><span style={{ inlineSize: `${Math.round(chip.bar * 100)}%` }} /></span>}
        <small>{chip.caption}</small>
      </li>)}
    </ol>}
    {note && <p>{note}</p>}
    {!prompt && <p><Link to={promptPath}>Follow your own text through every stage</Link></p>}
  </section>;
}
