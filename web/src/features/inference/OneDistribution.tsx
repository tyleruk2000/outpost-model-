/**
 * Section 7, one distribution three ways: one forward pass in the server (only from the
 * person's button; nothing is saved) gives the last position's scores over the whole
 * vocabulary, and the page applies three settings to them, in the code's order (top-k, then
 * temperature, then top-p), with `samplingMath.ts`, the browser's twin of the server's
 * arithmetic. For the chosen setting: each stage's tokens left and top probability, the 30
 * likeliest tokens as bars (the model's own probability beside the one after the settings),
 * and the running total top-p reads, with marks where top-k and top-p cut. Tables are the twins.
 */
import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { BarList } from "../../components/BarList";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LineChart, type ChartMarker } from "../../components/LineChart";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { readDistribution, type Distribution, type SamplingSetting } from "./inferenceApi";
import { shownToken } from "./ChangedPrompt";
import { distribution, GREEDY_BELOW, nats, percent, probability, stages, topKTie } from "./samplingMath";

/** The design's three columns: the model's own; cooler with top-p 0.9; hotter with top-k 20. */
export const DEFAULT_COLUMNS: SamplingSetting[] = [
  { temperature: 1, top_k: null, top_p: 1 },
  { temperature: 0.7, top_k: null, top_p: 0.9 },
  { temperature: 1.5, top_k: 20, top_p: 1 },
];
const NAMES = ["A", "B", "C"] as const;
/** The bars and the table show this many of the likeliest tokens. */
export const SHOWN = 30;

interface Typed { temperature: string; top_k: string; top_p: string }
const typed = (setting: SamplingSetting): Typed => ({ temperature: String(setting.temperature), top_k: setting.top_k === null ? "" : String(setting.top_k), top_p: String(setting.top_p) });

/** The typed setting, or the reason it cannot be used (the server's own bounds). */
export function readSetting(value: Typed, vocab: number): SamplingSetting | string {
  const temperature = Number(value.temperature);
  if (value.temperature.trim() === "" || !Number.isFinite(temperature) || temperature < 0 || temperature > 2) return "Temperature must be a number from 0 to 2.";
  const topK = value.top_k.trim() === "" ? null : Number(value.top_k);
  if (topK !== null && (!Number.isInteger(topK) || topK < 1 || topK > vocab)) return `Top-k must be a whole number from 1 to the vocabulary’s ${formatCount(vocab)}, or empty for off.`;
  const topP = Number(value.top_p);
  if (value.top_p.trim() === "" || !Number.isFinite(topP) || topP <= 0 || topP > 1) return "Top-p must be above 0 and at most 1.";
  return { temperature, top_k: topK, top_p: topP };
}

export const settingWords = (setting: SamplingSetting) => setting.temperature < GREEDY_BELOW
  ? `greedy${setting.top_k ? `, top-k ${setting.top_k}` : ""}${setting.top_p < 1 ? `, top-p ${setting.top_p}` : ""}`
  : `temperature ${setting.temperature}, top-k ${setting.top_k ?? "off"}, top-p ${setting.top_p}`;

export function OneDistribution({ request, disabled }: {
  request: { run_id: string; step: number | null; text: string | null; confirm_private: boolean } | null; disabled: boolean;
}) {
  const read = useMutation({ mutationFn: () => readDistribution(request!) });
  const [columns, setColumns] = useState<Typed[]>(() => DEFAULT_COLUMNS.map(typed));
  const [chosen, setChosen] = useState(0);
  return <div className="inside-part">
    <p>One forward pass of the prompt in the server, on the processor, gives the model’s scores (<GlossaryTerm term="Logit">logits</GlossaryTerm>) for every token of the vocabulary as the next one. This page then applies three settings to those same scores, in the order the lab’s code applies them: <GlossaryTerm term="Top-k">top-k</GlossaryTerm>, then <GlossaryTerm term="Temperature">temperature</GlossaryTerm>, then <GlossaryTerm term="Top-p">top-p</GlossaryTerm>. Nothing is saved; change a setting and the page works it out again.</p>
    <div className="inside-actions">
      <Explained action="inference.distribution.read">{control => <button {...control} type="button" className="button" disabled={!request || disabled || read.isPending} onClick={() => read.mutate()}>Read the next-token scores</button>}</Explained>
      {!request && <span className="inside-caption">Choose a saved GPT first.</span>}
    </div>
    <div aria-live="polite">{read.isPending && <Loading label="Working out the next-token scores" />}</div>
    {read.isError && <ErrorState error={read.error} retry={() => read.mutate()} />}
    {!read.data && !read.isPending && !read.isError && <p className="inside-caption">Nothing read yet: the scores come from one forward pass when you press the button.</p>}
    {read.data && <Columns data={read.data} columns={columns} chosen={chosen} onChoose={setChosen}
      onChange={(index, value) => setColumns(previous => previous.map((column, at) => (at === index ? value : column)))} />}
  </div>;
}

function Columns({ data, columns, chosen, onChoose, onChange }: {
  data: Distribution; columns: Typed[]; chosen: number; onChoose: (index: number) => void; onChange: (index: number, value: Typed) => void;
}) {
  const { logits, token_texts: texts } = data;
  const V = logits.length;
  const settings = columns.map(column => readSetting(column, V));
  // Worked out again on every change of a setting: a few sorts of the vocabulary.
  const numbers = settings.map(setting => (typeof setting === "string" ? null : distribution(logits, setting)));
  const field = (name: keyof Typed) => ({ value: columns[chosen]![name], onChange: (event: { target: { value: string } }) => onChange(chosen, { ...columns[chosen]!, [name]: event.target.value }) });
  const setting = settings[chosen]!;
  const promptText = data.prompt.texts.map(shownToken).join("");
  return <>
    <p>The scores for the token after <q className="inside-quote">{promptText}</q> ({formatCount(data.prompt.ids.length)} tokens {data.prompt.source === "typed" ? "of the prompt you typed" : "of the run’s held-back text"}; ␣ marks a space and ↵ a new line), over all {formatCount(V)} tokens, from run {data.run_id} step {formatCount(data.step)}.</p>
    <TableScroll label="The three settings compared">
      <table className="data-table teaching-table">
        <caption>The same scores under three settings: tokens the cuts left, the top token’s probability, the <GlossaryTerm term="Entropy">entropy</GlossaryTerm>, and the probability the cuts removed before the rest was scaled back up to 1</caption>
        <thead><tr><th scope="col">Setting</th><th scope="col">Tokens left</th><th scope="col">Top token’s probability</th><th scope="col">Entropy</th><th scope="col">Probability cut</th></tr></thead>
        <tbody>{numbers.map((row, index) => <tr key={NAMES[index]}>
          <th scope="row">{NAMES[index]}: {typeof settings[index] === "string" ? "not a usable setting" : settingWords(settings[index] as SamplingSetting)}</th>
          {row ? <><td className="inside-num">{formatCount(row.tokensLeft)} of {formatCount(V)}</td><td className="inside-num">{probability(row.topProbability)}</td><td className="inside-num">{nats(row.entropy)}</td><td className="inside-num">{percent(row.massCut)}</td></>
            : <td colSpan={4}>{settings[index] as string}</td>}
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <div className="inside-tabs" role="group" aria-label="Setting shown below">
      {NAMES.map((name, index) => <button key={name} type="button" className="button button--small" data-no-explain="view" aria-pressed={chosen === index} onClick={() => onChoose(index)}>Setting {name}</button>)}
    </div>
    <fieldset className="inside-fields">
      <legend>Setting {NAMES[chosen]}</legend>
      <Explained id="inference.distribution.temperature">{control => <label>Temperature<input {...control} type="number" min={0} max={2} step={0.1} inputMode="decimal" {...field("temperature")} /></label>}</Explained>
      <Explained id="inference.distribution.top_k">{control => <label>Top-k<input {...control} type="number" min={1} max={V} inputMode="numeric" placeholder="off" {...field("top_k")} /></label>}</Explained>
      <Explained id="inference.distribution.top_p">{control => <label>Top-p<input {...control} type="number" min={0.01} max={1} step={0.05} inputMode="decimal" {...field("top_p")} /></label>}</Explained>
    </fieldset>
    {typeof setting === "string" ? <p role="alert">{setting}</p> : <Chosen logits={logits} texts={texts} setting={setting} name={NAMES[chosen]!} />}
    <p className="inside-caption">This page works in 64-bit numbers from the 32-bit scores the server sent; the lab’s tests hold its numbers to the server’s own, worked out from the same scores. The replies of section 8 are drawn by the server in 32-bit numbers, so a probability there can differ in its last digits.</p>
  </>;
}

function Chosen({ logits, texts, setting, name }: { logits: number[]; texts: string[]; setting: SamplingSetting; name: string }) {
  const V = logits.length;
  const steps = stages(logits, setting);
  const result = distribution(logits, setting);
  const shownOrder = steps.order.slice(0, SHOWN);
  const greedy = setting.temperature < GREEDY_BELOW;
  const tie = topKTie(logits, setting.top_k);
  const text = (id: number) => `“${shownToken(texts[id] ?? `#${id}`)}”`;
  const last = Math.min(V, Math.max(SHOWN, steps.topP.kept + 10, (setting.top_k ?? 0) + 10, 60));
  const markers: ChartMarker[] = [
    ...(setting.top_k && setting.top_k < V ? [{ x: setting.top_k, label: `top-k keeps ${setting.top_k}` }] : []),
    ...(!greedy && setting.top_p < 1 ? [{ x: steps.topP.kept, label: `top-p keeps ${steps.topP.kept}` }] : []),
  ];
  return <div className="inside-part">
    <h3>Setting {name}, step by step</h3>
    <TableScroll label={`Setting ${name}, step by step`}>
      <table className="data-table teaching-table">
        <caption>Each step of the settings in the order the code runs them, with the tokens still able to be drawn and the top token’s probability after it</caption>
        <thead><tr><th scope="col">Step</th><th scope="col">What the code does</th><th scope="col">Tokens left</th><th scope="col">Top token’s probability</th></tr></thead>
        <tbody>
          <tr><th scope="row">The model’s own</th><td>Softmax of the scores at temperature 1, nothing cut</td><td className="inside-num">{formatCount(steps.own.kept)}</td><td className="inside-num">{probability(steps.own.topProbability)}</td></tr>
          <tr><th scope="row">1. Top-k</th><td>{setting.top_k && setting.top_k < V ? `Keeps the ${formatCount(setting.top_k)} highest scores; the other ${formatCount(V - setting.top_k)} get minus infinity, a probability of exactly 0` : "Off: every score is kept"}{tie ? `. ${formatCount(tie.tied)} tokens share the score at the cut, and top-k keeps ${formatCount(tie.kept)} of them: this page keeps those with the lowest ids, while the lab’s code keeps whichever PyTorch’s top-k returns, which need not be the same ones` : ""}</td><td className="inside-num">{formatCount(steps.topK.kept)}</td><td className="inside-num">{probability(steps.topK.topProbability)}</td></tr>
          <tr><th scope="row">2. Temperature</th><td>{greedy ? `Below 0.0001: greedy, all the probability on the highest score${steps.topK.kept > 1 ? `; the other ${formatCount(steps.topK.kept - 1)} get 0` : ""}` : `Divides every kept score by ${setting.temperature} before softmax; it removes no token, it moves probability between them`}</td><td className="inside-num">{formatCount(steps.temperature.kept)}</td><td className="inside-num">{probability(steps.temperature.topProbability)}</td></tr>
          <tr><th scope="row">3. Top-p</th><td>{setting.top_p < 1 ? `Keeps the likeliest tokens until their running total first reaches ${setting.top_p}${steps.temperature.kept > steps.topP.kept ? `, here ${formatCount(steps.topP.kept)}, so the other ${formatCount(steps.temperature.kept - steps.topP.kept)} get 0` : ", here every one still in"}; then scales them back up to 1` : "1: every token is kept, the running total is not read"}</td><td className="inside-num">{formatCount(steps.topP.kept)}</td><td className="inside-num">{probability(steps.topP.topProbability)}</td></tr>
        </tbody>
      </table>
    </TableScroll>
    <p>After all three: <strong>{formatCount(result.tokensLeft)}</strong> of {formatCount(V)} tokens can be drawn; the top token has <strong>{probability(result.topProbability)}</strong>; the entropy is <strong>{nats(result.entropy)}</strong>; the cuts removed <strong>{percent(result.massCut)}</strong> of the probability (after temperature, before the rest was scaled back up).{greedy ? " Greedy: one token, entropy 0, nothing to cut." : ""}</p>
    <h3>The {SHOWN} likeliest tokens after the settings</h3>
    <BarList label={`Setting ${name}: the ${SHOWN} likeliest tokens`} format={probability} valueName="After the settings" compareName="The model’s own"
      items={shownOrder.map(id => ({ key: id, label: text(id), value: result.probabilities[id]!, compare: steps.ownProbabilities[id]! }))} />
    <div className="inside-part">
      <h3>The running total top-p reads</h3>
      <LineChart series={[{ name: "Running total after top-k and temperature", points: steps.running.slice(0, last).map((y, index) => ({ x: index + 1, y })), dots: true }]}
        xLabel="Rank, likeliest first" yLabel="Probability so far" formatX={value => (Number.isInteger(value) ? formatCount(value) : "")} formatY={probability}
        markers={markers} labelMarkers references={setting.top_p < 1 && !greedy ? [{ y: setting.top_p, label: `top-p ${setting.top_p}` }] : []} />
    </div>
    <VisualReading what={`The probabilities after top-k and temperature, added up from the likeliest token down, for the first ${formatCount(last)} ranks.`}
      how="Top-p keeps every token up to the first rank where the line reaches the dashed level; a marked rank is where a cut falls."
      why="On a confident step the line rises fast and top-p keeps few tokens; on an unsure step it rises slowly and keeps many."
      source="The scores of one forward pass, read just now; worked out in this page."
      limits="One position of one prompt; another prompt or position has another distribution." />
    <TableScroll label={`Setting ${name}: the ${SHOWN} likeliest tokens`}>
      <table className="data-table teaching-table">
        <caption>The {SHOWN} likeliest tokens after setting {name}: the model’s own probability, the running total after top-k and temperature, and the probability after every setting</caption>
        <thead><tr><th scope="col">Rank</th><th scope="col">Token</th><th scope="col">The model’s own</th><th scope="col">Running total</th><th scope="col">After the settings</th></tr></thead>
        <tbody>{shownOrder.map((id, index) => <tr key={id}>
          <th scope="row">{index + 1}</th><td className="inside-quote">{text(id)}</td>
          <td className="inside-num">{probability(steps.ownProbabilities[id]!)}</td>
          <td className="inside-num">{probability(steps.running[index]!)}</td>
          <td className="inside-num">{probability(result.probabilities[id]!)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </div>;
}
