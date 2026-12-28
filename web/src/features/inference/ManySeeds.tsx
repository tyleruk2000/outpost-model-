/**
 * Section 8, a whole reply over many seeds: the settings to compare (as typed), and from one
 * record of `sampling_lab.seed_sweep`, per setting the distinct replies, distinct-2, each
 * reply's repeated 4-gram share and mean surprise (worked out again here from the record's
 * tokens and log probabilities with `samplingMath.ts`, whose test holds them to the server's
 * summaries), and the first step where any two replies part; the replies themselves with
 * their seeds. With fewer than 3 seeds each reply is a dot and nothing is compared.
 */
import { useState } from "react";
import { BarList } from "../../components/BarList";
import { Explained } from "../../components/ControlHelp";
import { formatCount, formatNumber, formatPercent } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LineChart } from "../../components/LineChart";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import type { InferenceRecord, SamplingSetting, SeedsResult } from "./inferenceApi";
import { settingWords } from "./OneDistribution";
import { GREEDY_BELOW, meanSurpriseBits, repeated4gramShare } from "./samplingMath";
import { timedSeries, wholeTokens } from "./timeSeries";
import { median, MIN_TO_COMPARE, spreadOf } from "./timings";

/** One row of section 8's settings as typed; `use` leaves it in or out of the request. */
export interface SeedRow { use: boolean; temperature: string; top_k: string; top_p: string }
export const DEFAULT_SEED_ROWS: SeedRow[] = [
  { use: true, temperature: "0", top_k: "", top_p: "1" },
  { use: true, temperature: "0.7", top_k: "", top_p: "1" },
  { use: true, temperature: "1", top_k: "", top_p: "1" },
  { use: true, temperature: "1", top_k: "", top_p: "0.9" },
];
export interface SeedFields { rows: SeedRow[]; seeds: string; max_new_tokens: string; prompt_length: string }
export const NO_SEED_FIELDS: SeedFields = { rows: DEFAULT_SEED_ROWS, seeds: "", max_new_tokens: "", prompt_length: "" };

const whole = (value: string) => (value.trim() !== "" && Number.isFinite(Number(value)) ? Number(value) : undefined);

/** The request's settings: the rows in use as numbers (an empty top-k is off), and the counts typed. The server checks each. */
export function seedSettings(fields: SeedFields): Record<string, unknown> {
  const settings = fields.rows.filter(row => row.use).map(row => ({
    temperature: whole(row.temperature) ?? 1, top_k: whole(row.top_k) ?? null, top_p: whole(row.top_p) ?? 1,
  }));
  const counts = Object.fromEntries((["seeds", "max_new_tokens", "prompt_length"] as const).flatMap(name => (whole(fields[name]) === undefined ? [] : [[name, whole(fields[name])]])));
  return { settings, ...counts };
}

export function SeedFieldsForm({ fields, onChange, caps, disabled }: { fields: SeedFields; onChange: (fields: SeedFields) => void; caps: Record<string, unknown>; disabled: boolean }) {
  const row = (index: number, name: keyof SeedRow) => {
    const value = fields.rows[index]!;
    const set = (next: SeedRow[keyof SeedRow]) => onChange({ ...fields, rows: fields.rows.map((entry, at) => (at === index ? { ...entry, [name]: next } : entry)) });
    return name === "use" ? { checked: value.use, onChange: (event: { target: { checked: boolean } }) => set(event.target.checked) }
      : { value: value[name] as string, onChange: (event: { target: { value: string } }) => set(event.target.value) };
  };
  const count = (name: "seeds" | "max_new_tokens" | "prompt_length") => ({ value: fields[name], onChange: (event: { target: { value: string } }) => onChange({ ...fields, [name]: event.target.value }) });
  return <fieldset className="inside-fields" disabled={disabled}>
    <legend>The settings to compare (empty fields take the lab’s defaults)</legend>
    {fields.rows.map((_, index) => <fieldset key={index} className="inside-fields inside-wide">
      <legend>Setting {index + 1}</legend>
      <Explained id="inference.seeds.use">{control => <label className="inside-check"><input {...control} type="checkbox" {...row(index, "use")} />Use this setting</label>}</Explained>
      <Explained id="inference.seeds.temperature">{control => <label>Temperature<input {...control} type="number" min={0} max={2} step={0.1} inputMode="decimal" {...row(index, "temperature")} /></label>}</Explained>
      <Explained id="inference.seeds.top_k">{control => <label>Top-k<input {...control} type="number" min={1} inputMode="numeric" placeholder="off" {...row(index, "top_k")} /></label>}</Explained>
      <Explained id="inference.seeds.top_p">{control => <label>Top-p<input {...control} type="number" min={0.01} max={1} step={0.05} inputMode="decimal" {...row(index, "top_p")} /></label>}</Explained>
    </fieldset>)}
    <Explained id="inference.seeds.seeds">{control => <label>Seeds<input {...control} type="number" min={2} max={Number(caps.seeds ?? 32)} inputMode="numeric" placeholder="16" {...count("seeds")} /></label>}</Explained>
    <Explained id="inference.seeds.max_new_tokens">{control => <label>Reply length<input {...control} type="number" min={1} max={Number(caps.max_new_tokens ?? 64)} inputMode="numeric" placeholder="48, or what the context leaves" {...count("max_new_tokens")} /></label>}</Explained>
    <Explained id="inference.seeds.prompt_length">{control => <label>Prompt length<input {...control} type="number" min={1} inputMode="numeric" placeholder="16, or a quarter of the context" {...count("prompt_length")} /></label>}</Explained>
  </fieldset>;
}

const share = (value: number) => formatPercent(value, { digits: 1 });
// Three decimals: the replies of one setting differed in the third on a small trained run, and
// a dot chart's marks must not sit apart while their printed numbers read the same.
const bits = (value: number) => `${formatNumber(value, { digits: 3, minDigits: 3 })} bits`;

/** When every reply has the same value, a sentence instead of a dot chart (a flat chart's axis would run below 0). */
function sameEverywhere(values: number[], format: (value: number) => string) {
  return values.length && values.every(value => value === values[0])
    ? <p>Every reply: {format(values[0]!)}.</p> : null;
}

/** The first step where any two replies part, in words. */
export function firstDifferenceWords(value: number | null, setting: SamplingSetting, replies: number): string {
  if (replies < 2) return "not shown: one reply";
  if (value !== null) return `step ${value}`;
  return setting.temperature < GREEDY_BELOW ? "never (greedy ignores the seed)" : "never";
}

export function ManySeeds({ record, tokenText }: { record: InferenceRecord<SeedsResult>; tokenText: (id: number) => string }) {
  const { result } = record;
  const [all, setAll] = useState(false);
  const S = result.seeds;
  const few = S < MIN_TO_COMPARE;
  const rows = result.by_setting.map((entry, index) => ({
    entry, index, name: `${index + 1}: ${settingWords(entry.settings)}`,
    shares: result.max_new_tokens >= 8 ? entry.replies.map(reply => repeated4gramShare(reply.tokens)) : null,
    surprise: entry.replies.map(reply => meanSurpriseBits(reply.log_probabilities)),
  }));
  const dots = (values: (row: typeof rows[number]) => number[] | null, name: string) =>
    timedSeries(name, rows.map(row => ({ x: row.index + 1, values: values(row) ?? [] })), 1, { each: "one dot a reply" });
  return <div className="inside-part">
    <p>The model wrote {formatCount(S)} replies of {formatCount(result.max_new_tokens)} tokens for each setting, after the same prompt of {formatCount(result.prompt.length)} tokens, one <GlossaryTerm term="Seed">seed</GlossaryTerm> each (0 to {S - 1}), with the cache. The server draws in 32-bit numbers.</p>
    <ul className="inside-caption">
      <li>Distinct replies: how many of the {formatCount(S)} token sequences differ.</li>
      <li><GlossaryTerm term="Distinct-2">Distinct-2</GlossaryTerm>: the different pairs of neighbouring tokens over all the replies’ pairs (pairs never span two replies): 1 when no pair repeats, near 0 when the replies keep saying the same thing.</li>
      <li><GlossaryTerm term="Repeated 4-gram share">Repeated 4-gram share</GlossaryTerm>: of a reply’s runs of four tokens, the share equal to a run that started earlier in the same reply. These are tokens, not words, so the number depends on the <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm>: a character model repeats letters, a byte-pair model pieces of words.</li>
      <li>Mean <GlossaryTerm term="Surprise">surprise</GlossaryTerm>: the mean over a reply’s tokens of −log₂ of the probability the model itself gave each (temperature 1, no cuts), in bits a token.</li>
      <li>First difference: the first step at which any two replies differ.</li>
    </ul>
    {few && <p role="note">This record has fewer than {MIN_TO_COMPARE} seeds, so each reply is drawn as a dot, with no median, no range and no comparison between the settings.</p>}
    {result.max_new_tokens < 8 && <p role="note">The replies are under 8 tokens, so the repeated 4-gram share is not shown.</p>}
    <div className="inside-charts">
      <div className="inside-part">
        <h3>Distinct replies of {S}</h3>
        <BarList label="Distinct replies of each setting" max={S} format={value => `${formatCount(value)} of ${formatCount(S)}`}
          items={rows.map(row => ({ key: row.index, label: row.name, value: row.entry.summary.distinct_replies, missing: "not shown" }))} />
      </div>
      <div className="inside-part">
        <h3>Distinct-2</h3>
        <BarList label="Distinct-2 of each setting" max={1} format={value => formatNumber(value, { digits: 3, minDigits: 3 })}
          items={rows.map(row => ({ key: row.index, label: row.name, value: row.entry.summary.distinct_2, missing: "not shown" }))} />
      </div>
      {few ? <>
        {rows[0]!.shares && <div className="inside-part">
          <h3>Repeated 4-gram share, each reply</h3>
          {sameEverywhere(rows.flatMap(row => row.shares ?? []), share)
            ?? <LineChart series={dots(row => row.shares, "Repeated 4-gram share")} xLabel="Setting" yLabel="Share" formatX={wholeTokens} formatY={share} />}
        </div>}
        <div className="inside-part">
          <h3>Mean surprise, each reply</h3>
          {sameEverywhere(rows.flatMap(row => row.surprise), bits)
            ?? <LineChart series={dots(row => row.surprise, "Mean surprise")} xLabel="Setting" yLabel="Bits a token" formatX={wholeTokens} formatY={value => formatNumber(value, { digits: 3 })} />}
        </div>
      </> : <>
        {rows[0]!.shares && <div className="inside-part">
          <h3>Repeated 4-gram share, median of the replies</h3>
          <BarList label="Repeated 4-gram share of each setting, median" max={1} format={share}
            items={rows.map(row => ({ key: row.index, label: row.name, value: row.shares ? median(row.shares) : null, missing: "not shown" }))} />
        </div>}
        <div className="inside-part">
          <h3>Mean surprise, median of the replies</h3>
          <BarList label="Mean surprise of each setting, median" format={bits}
            items={rows.map(row => ({ key: row.index, label: row.name, value: median(row.surprise) }))} />
        </div>
      </>}
    </div>
    <VisualReading what="For each setting, measures of its replies: how many differ, how varied their neighbouring pairs are, how much each repeats itself, and how surprising the model itself finds them."
      how={few ? "Bars are one number per setting; on the dot charts each dot is one reply, the setting numbered across." : "Bars are one number per setting; the 4-gram share and the surprise are the median over the replies, whose range is in the table."}
      why="A lower temperature and tighter cuts leave the draw fewer likely tokens, so replies can agree more and repeat more; a higher temperature spreads the draw. What they did on this run is in the numbers."
      source={`This record’s ${formatCount(S * rows.length)} replies, worked out again in this page from their tokens and the model’s own log probabilities.`}
      limits="One prompt; counts of tokens, not words. The seeds are 0 upwards, the same for every setting." />
    <TableScroll label="Section 8 by setting">
      <table className="data-table teaching-table">
        <caption>Each setting’s measures over its replies (median, and the range over the replies)</caption>
        <thead><tr><th scope="col">Setting</th><th scope="col">Distinct replies</th><th scope="col">Distinct-2</th><th scope="col">Repeated 4-gram share</th><th scope="col">Mean surprise</th><th scope="col">First difference</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.index}>
          <th scope="row">{row.name}</th>
          <td className="inside-num">{row.entry.summary.distinct_replies === null ? "not shown" : `${row.entry.summary.distinct_replies} of ${S}`}</td>
          <td className="inside-num">{row.entry.summary.distinct_2 === null ? "not shown" : formatNumber(row.entry.summary.distinct_2, { digits: 3, minDigits: 3 })}</td>
          <td className="inside-num">{row.shares ? (few ? row.shares.map(share).join(", ") : spreadOf({ median: median(row.shares), min: Math.min(...row.shares), max: Math.max(...row.shares), count: row.shares.length }, share)) : "not shown"}</td>
          <td className="inside-num">{few ? row.surprise.map(bits).join(", ") : spreadOf({ median: median(row.surprise), min: Math.min(...row.surprise), max: Math.max(...row.surprise), count: row.surprise.length }, bits)}</td>
          <td className="inside-num">{firstDifferenceWords(row.entry.summary.first_difference, row.entry.settings, row.entry.replies.length)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <h3>The replies</h3>
    <TableScroll label="Section 8’s replies">
      <table className="data-table teaching-table">
        <caption>{all ? "Every reply" : "The first four replies of each setting"}, with its seed (␣ marks a space and ↵ a new line)</caption>
        <thead><tr><th scope="col">Setting</th><th scope="col">Seed</th><th scope="col">Reply</th></tr></thead>
        <tbody>{rows.flatMap(row => row.entry.replies.slice(0, all ? undefined : 4).map(reply => <tr key={`${row.index}-${reply.seed}`}>
          <th scope="row">{row.index + 1}</th><td className="inside-num">{reply.seed}</td>
          <td className="inside-quote">{reply.tokens.map(tokenText).join("")}</td>
        </tr>))}</tbody>
      </table>
    </TableScroll>
    {S > 4 && <Explained id="inference.seeds.all">{control => <label className="inside-check"><input {...control} type="checkbox" checked={all} onChange={event => setAll(event.target.checked)} />Show every reply</label>}</Explained>}
  </div>;
}
