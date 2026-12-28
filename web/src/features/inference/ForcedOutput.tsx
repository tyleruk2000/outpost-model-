/**
 * Section 9, forcing output to a grammar: the shape and settings (as typed), and from one
 * record of `constrained.py` through `worker.py` and `jobs._tally`: whether this vocabulary can
 * write the shape at all, the replies free and forced counted as valid for this lesson's
 * grammar, shaped and right (nested, each through the shared `PassRate`), a forced reply that
 * is valid and still wrong, and one forced reply step by step with the constrained step as a
 * process flow. Nothing here says how any other program forces its output.
 */
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import type { Unit } from "../../components/passRateStats";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowNode } from "../../components/processFlow/types";
import { TableScroll } from "../../components/TableScroll";
import { shownToken } from "./ChangedPrompt";
import { plannedStep, recordedStep } from "./constrainedStepFlow";
import type { CardsPrompt, Checks, Counts, ForcedResult, InferenceRecord } from "./inferenceApi";
import { GREEDY_BELOW, probability } from "./samplingMath";
import { ms, spreadWords } from "./timings";

export type Shape = "record" | "any" | "fields";
export interface FieldRow { key: string; kind: string }
export interface ForcedFields { shape: Shape; fields: FieldRow[]; cards: string; max_new_tokens: string; temperature: string; top_k: string }
export const NO_FORCED_FIELDS: ForcedFields = {
  shape: "record", fields: [{ key: "", kind: "text" }, { key: "", kind: "text" }, { key: "", kind: "text" }, { key: "", kind: "text" }],
  cards: "", max_new_tokens: "", temperature: "", top_k: "",
};
const KIND_WORDS: Record<string, string> = { text: "text", "whole number": "a whole number", "true or false": "true or false" };

const number = (value: string) => (value.trim() !== "" && Number.isFinite(Number(value)) ? Number(value) : undefined);

/** The request's settings: the shape, its keys for a shape of your own, and the numbers typed. The server checks each. */
export function forcedSettings(fields: ForcedFields): Record<string, unknown> {
  const numbers = Object.fromEntries((["cards", "max_new_tokens", "temperature", "top_k"] as const).flatMap(name => (number(fields[name]) === undefined ? [] : [[name, number(fields[name])]])));
  return { shape: fields.shape, ...(fields.shape === "fields" ? { fields: fields.fields.filter(row => row.key.trim()).map(row => ({ key: row.key, kind: row.kind })) } : {}), ...numbers };
}

export function ForcedFieldsForm({ fields, onChange, caps, disabled }: { fields: ForcedFields; onChange: (fields: ForcedFields) => void; caps: Record<string, unknown>; disabled: boolean }) {
  const kinds = (caps.kinds as string[] | undefined) ?? Object.keys(KIND_WORDS);
  const value = (name: "cards" | "max_new_tokens" | "temperature" | "top_k") => ({ value: fields[name], onChange: (event: { target: { value: string } }) => onChange({ ...fields, [name]: event.target.value }) });
  const row = (index: number, name: keyof FieldRow) => ({ value: fields.fields[index]![name], onChange: (event: { target: { value: string } }) => onChange({ ...fields, fields: fields.fields.map((entry, at) => (at === index ? { ...entry, [name]: event.target.value } : entry)) }) });
  return <fieldset className="inside-fields" disabled={disabled}>
    <legend>The shape and the replies (empty fields take the lab’s defaults)</legend>
    <Explained id="inference.forced.shape">{control => <label className="inside-wide">Shape<select {...control} value={fields.shape} onChange={event => onChange({ ...fields, shape: event.target.value as Shape })}>
      <option value="record">A record with name (text) and count (a whole number)</option>
      <option value="any">Any object</option>
      <option value="fields">Keys of your own</option>
    </select></label>}</Explained>
    {fields.shape === "fields" && fields.fields.map((_, index) => <fieldset key={index} className="inside-fields inside-wide">
      <legend>Key {index + 1} (empty: not used)</legend>
      <Explained id="inference.forced.key">{control => <label>Key<input {...control} type="text" maxLength={40} {...row(index, "key")} /></label>}</Explained>
      <Explained id="inference.forced.kind">{control => <label>Kind<select {...control} {...row(index, "kind")}>
        {kinds.map(kind => <option key={kind} value={kind}>{KIND_WORDS[kind] ?? kind}</option>)}
      </select></label>}</Explained>
    </fieldset>)}
    <Explained id="inference.forced.cards">{control => <label>Replies each way<input {...control} type="number" min={1} max={Number(caps.cards ?? 32)} inputMode="numeric" placeholder="16" {...value("cards")} /></label>}</Explained>
    <Explained id="inference.forced.max_new_tokens">{control => <label>Reply length<input {...control} type="number" min={1} max={Number(caps.max_new_tokens ?? 64)} inputMode="numeric" placeholder="64, or what the context leaves" {...value("max_new_tokens")} /></label>}</Explained>
    <Explained id="inference.forced.temperature">{control => <label>Temperature<input {...control} type="number" min={0} max={2} step={0.1} inputMode="decimal" placeholder="1" {...value("temperature")} /></label>}</Explained>
    <Explained id="inference.forced.top_k">{control => <label>Top-k<input {...control} type="number" min={1} inputMode="numeric" placeholder="off" {...value("top_k")} /></label>}</Explained>
    <p className="inside-caption inside-wide">Every shape writes ASCII only. The record and keys of your own have no spaces between the parts; any object allows one space after a colon or a comma, and nowhere else outside a text.</p>
  </fieldset>;
}

/** The counts' unit: record cards are cases drawn by the lab; one typed prompt repeated is seeds, or the same request when greedy. */
function unitOf(prompt: CardsPrompt, temperature: number): { unit: Unit; of: string } {
  if (prompt.source === "record cards") return { unit: "cases", of: "card" };
  return temperature < GREEDY_BELOW ? { unit: "same-request", of: "reply" } : { unit: "seeds", of: "seed" };
}

function Tally({ counts, total, unit, of, way, cutOff }: { counts: Counts; total: number; unit: Unit; of: string; way: string; cutOff?: number }) {
  return <div className="inside-part">
    <h4>{way}</h4>
    <ul>
      <li>Valid for this lesson’s grammar: <PassRate right={counts.valid} total={total} unit={unit} of={of} />
        <ul>
          <li>and shaped: <PassRate right={counts.shaped} total={total} unit={unit} of={of} explain={false} />
            <ul><li>and right: {counts.right === null ? "not checked" : <PassRate right={counts.right} total={total} unit={unit} of={of} explain={false} />}</li></ul>
          </li>
        </ul>
      </li>
      {cutOff !== undefined && <li>Cut off by the reply length before the object closed: {formatCount(cutOff)} of {formatCount(total)}</li>}
    </ul>
  </div>;
}

const marks = (checks: Checks) => [checks.valid ? "valid" : "not valid", checks.shaped ? "shaped" : "not shaped", checks.right === null ? "right not checked" : checks.right ? "right" : "not right"].join(", ");
const visible = (text: string) => [...text].map(shownToken).join("");

export function ForcedOutput({ record }: { record: InferenceRecord<ForcedResult> }) {
  const { result } = record;
  const prompt = record.prompt as CardsPrompt;
  const temperature = Number(record.settings.temperature ?? 1);
  const { unit, of } = unitOf(prompt, temperature);
  const [replyAsked, setReply] = useState(0);
  const [stepAsked, setStep] = useState(0);
  const replyIndex = Math.min(Math.max(replyAsked, 0), Math.max(result.replies.length - 1, 0));
  const reply = result.replies[replyIndex];
  const steps = reply?.forced.steps ?? [];
  const stepIndex = Math.min(Math.max(stepAsked, 0), Math.max(steps.length - 1, 0));
  const step = steps[stepIndex];
  const drawn = step ? recordedStep(step, steps.length, `Section 9’s record: reply ${replyIndex + 1}, step ${stepIndex}`) : null;
  const detail = (node: FlowNode) => drawn?.details[node.id] ? <p>{drawn.details[node.id]}</p> : null;
  const card = (index: number) => prompt.cards?.[index]?.prompt ?? null;
  const validWrong = result.replies.findIndex(entry => entry.checks.forced.shaped && entry.checks.forced.right === false);
  const shape = record.settings.shape === "any" ? "any object" : record.settings.shape === "fields" ? "keys of your own" : "the record with name and count";
  return <div className="inside-part">
    <p>The shape: {shape}. {prompt.source === "record cards" ? `Each reply follows its own record card (“${visible(card(0) ?? "")}” is the first), so the right values are known.` : "Every reply follows the prompt you typed, so whether the values are right is not checked."} {formatCount(result.replies.length)} replies each way, <strong>free</strong> (the model’s own draw) and <strong>forced</strong> (the lesson’s <GlossaryTerm term="Constrained decoding">constrained decoding</GlossaryTerm>), with the same seeds and settings.</p>
    {result.feasibility.feasible
      ? <p>Before anything ran, the lesson worked out from the vocabulary’s tokens that a complete reply of this shape needs at least {formatCount(result.feasibility.fewest_tokens ?? 0)} tokens; the reply length is {formatCount(Number(record.settings.max_new_tokens))}. Working out every state’s <GlossaryTerm term="Allowed set">allowed set</GlossaryTerm> for this took {ms(result.preparation_ms)}, before the first step.</p>
      : <p role="status">This vocabulary cannot write the shape in these tokens, so nothing was written: {result.feasibility.message}</p>}
    {result.tally && <>
      <h3>Free and forced, counted</h3>
      <div className="inside-charts">
        <Tally counts={result.tally.free} total={result.tally.replies} unit={unit} of={of} way="Free" />
        <Tally counts={result.tally.forced} total={result.tally.replies} unit={unit} of={of} way="Forced" cutOff={result.tally.forced.cut_off} />
      </div>
      <ul className="inside-caption">
        <li>Valid, forced: {record.meanings.forced_valid}</li>
        <li>Valid, free: {record.meanings.free_valid}</li>
        <li>Shaped: {record.meanings.shaped}</li>
        <li>Right: {record.meanings.right}</li>
      </ul>
      {validWrong >= 0 && <p role="note">Valid is not correct. Reply {validWrong + 1}, forced, is valid for this lesson’s grammar and has the shape: <q className="inside-quote">{visible(result.replies[validWrong]!.forced.text)}</q>{card(validWrong) ? <>, but its card was <q className="inside-quote">{visible(card(validWrong)!)}</q></> : ""}. The grammar decides what can be written; the model only chooses among it.</p>}

      <h3>One forced reply, step by step</h3>
      <div className="inside-stepper">
        <Explained id="inference.forced.reply">{control => <label>Reply<select {...control} value={replyIndex} onChange={event => { setReply(Number(event.target.value)); setStep(0); }}>
          {result.replies.map((entry, index) => <option key={index} value={index}>Reply {index + 1}, seed {entry.seed}</option>)}
        </select></label>}</Explained>
      </div>
      {/* Back, the step and Next stay together on one line, as section 1's are. */}
      <div className="inside-stepper">
        <button type="button" className="button button--small" data-no-explain="view" disabled={stepIndex <= 0} onClick={() => setStep(stepIndex - 1)}>Back</button>
        <Explained id="inference.forced.step">{control => <label>Step of the reply<input {...control} type="number" min={0} max={steps.length - 1} value={stepIndex} onChange={event => setStep(Number(event.target.value))} /></label>}</Explained>
        <button type="button" className="button button--small" data-no-explain="view" disabled={stepIndex >= steps.length - 1} onClick={() => setStep(stepIndex + 1)}>Next</button>
        <span className="inside-caption">of 0 to {steps.length - 1}</span>
      </div>
      {step && <p className="inside-summary" aria-live="polite">Step {stepIndex}: {step.state}. {formatCount(step.allowed_count)} of {formatCount(step.vocab_size)} tokens allowed{step.forced ? " (forced: only one)" : ""}{step.budget_removed ? `; the budget rule took away ${formatCount(step.budget_removed)} more so the reply can finish in time` : ""}. The model’s own probability on the allowed tokens, at temperature 1 with no cuts: {probability(step.allowed_share)}. Drew “{shownToken(step.text)}”.</p>}
      {step && <div className="inside-charts">
        <div className="inside-part">
          <h4>What the model wanted: its five likeliest, temperature 1, no cuts</h4>
          <ol>{step.wanted.map(entry => <li key={entry.id}><span className="inside-quote">“{shownToken(entry.text)}”</span> {probability(entry.prob)}</li>)}</ol>
        </div>
        <div className="inside-part">
          <h4>What it was allowed: the five likeliest after the mask and the settings</h4>
          <ol>{step.allowed_top.map(entry => <li key={entry.id}><span className="inside-quote">“{shownToken(entry.text)}”</span> {probability(entry.prob)} (the model’s own {probability(entry.model_prob)})</li>)}</ol>
        </div>
      </div>}
      <div className="inside-frame">
        <ProcessFlow label="One step of a forced reply" record={drawn?.record ?? plannedStep()} detail={detail} />
      </div>
      <p className="inside-caption">The grammar fixes the text, not how it is cut into tokens: where a vocabulary has tokens such as {"{"} and {"{\""}, more than one can be allowed even in the fixed parts.</p>

      <TableScroll label="Section 9, the chosen reply's steps">
        <table className="data-table teaching-table">
          <caption>Every step of forced reply {replyIndex + 1}: the machine’s state, the tokens allowed and those the budget rule removed, the model’s own probability on the allowed tokens (temperature 1, no cuts), and the token drawn</caption>
          <thead><tr><th scope="col">Step</th><th scope="col">State</th><th scope="col">Allowed</th><th scope="col">Removed by the budget rule</th><th scope="col">Model’s own probability on allowed</th><th scope="col">Drawn</th></tr></thead>
          <tbody>{steps.map(entry => <tr key={entry.index}>
            <th scope="row">{entry.index}</th><td>{entry.state}</td>
            <td className="inside-num">{formatCount(entry.allowed_count)}{entry.forced ? " (forced)" : ""}</td>
            <td className="inside-num">{formatCount(entry.budget_removed)}</td>
            <td className="inside-num">{probability(entry.allowed_share)}</td>
            <td className="inside-quote">“{shownToken(entry.text)}”</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>
      <p className="inside-caption">{record.meanings.budget_removed}</p>

      <h3>The time a step took</h3>
      {result.summary && <p>Median over every step, forced: the forward pass {spreadWords(result.summary.forced_forward_ms)}; the budget rule and the mask {spreadWords(result.summary.forced_mask_ms)}; the mask, settings and draw together {spreadWords(result.summary.forced_pick_ms)}. Free: the forward pass {spreadWords(result.summary.free_forward_ms)}; the settings and draw {spreadWords(result.summary.free_pick_ms)}. {record.meanings.mask_ms}</p>}

      <TableScroll label="Section 9's replies">
        <table className="data-table teaching-table inside-replies">
          <caption>Each reply free and forced, with its checks (␣ marks a space and ↵ a new line)</caption>
          <thead><tr><th scope="col">Reply</th><th scope="col">Seed</th><th scope="col">Forced</th><th scope="col">Forced checks</th><th scope="col">Free</th><th scope="col">Free checks</th></tr></thead>
          <tbody>{result.replies.map((entry, index) => <tr key={index}>
            <th scope="row" data-label="Reply">{index + 1}</th><td className="inside-num" data-label="Seed">{entry.seed}</td>
            <td className="inside-quote" data-label="Forced">{visible(entry.forced.text)}</td><td data-label="Forced checks">{marks(entry.checks.forced)}</td>
            <td className="inside-quote" data-label="Free">{visible(entry.free.text)}</td><td data-label="Free checks">{marks(entry.checks.free)}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </>}
  </div>;
}
