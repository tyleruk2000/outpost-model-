/**
 * Surprise: how unexpected the model found each token of a text
 * (`POST /api/inspect/surprise`), which is the loss, token by token.
 *
 * - A text box of its own, filled at first with the opening of the run's training
 *   text (the dataset's preview) when the dataset is still here, else with the
 *   prompt; buttons put either back, so a passage the model trained on can be set
 *   against one of the person's own. Each text scored is listed with its mean, to
 *   compare.
 * - The text as tokens shaded by surprise on the heat scale (a legend in nats and as
 *   a probability), the first token drawn apart: nothing came before it to predict it
 *   from. Long texts are shown a page of tokens at a time; the chart and the list
 *   of the hardest tokens cover all of it.
 * - The mean ("this is the loss") in nats and bits, the perplexity and the uniform
 *   level ln V; a chart of every token's surprise with the mean and the uniform level
 *   marked; the chosen token's probability, rank and what the model expected.
 * - A second checkpoint: the shading switches to the difference (the second's
 *   surprise less this one's) on the diverging scale.
 */

import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useEffect, useId, useState } from "react";
import type { RunInfo, SurpriseResult, SurpriseToken } from "../../api/types";
import { BarList } from "../../components/BarList";
import { ReproduceThis } from "../../components/ReproduceThis";
import { formatValue } from "../../components/chart";
import { formatCount, formatProbability } from "../../components/format";
import { HeatLegend, stepOf } from "../../components/Heatmap";
import { LineChart } from "../../components/LineChart";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { exactText, type TokenMark, type TokenShade, TokenStrip } from "../../components/TokenStrip";
import { datasetQuery } from "../datasets/queries";
import { CheckpointPicker } from "./CheckpointPicker";
import { Panel } from "./Panel";
import { shortId } from "../runs/queries";
import { type SecondCheckpoint, type SurpriseInput, surpriseQuery } from "./queries";
import { chooseStep, type ExploreParams, parseCheckpoint, savedSteps, type SurpriseSource } from "./state";
import "./surprise.css";

/** How many tokens the strip shows at once: a 20,000-token text would be too many boxes to draw. */
export const PAGE_TOKENS = 1000;
/** How many of the most surprising tokens are listed. */
const HARDEST = 10;
/** The most texts kept in the list of those scored. */
const HISTORY = 6;

export const NOTHING_BEFORE = "nothing to predict from: no token came before it";

const LN2 = Math.log(2);
const nats = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** A surprise in nats, to two places: "2.31". */
export function formatNats(value: number): string {
  return nats.format(value);
}

/** A signed change in nats: "+0.52", "−0.31". */
export function formatChange(value: number): string {
  const written = nats.format(Math.abs(value));
  if (written === nats.format(0)) return written;
  return `${value < 0 ? "−" : "+"}${written}`;
}

/** A probability a person can read at any size: "12.3%", or "1 in 45,000" when under a tenth of a percent. */
export function formatChance(prob: number): string {
  if (prob >= 0.0005 || prob === 0) return formatProbability(prob);
  return `1 in ${formatCount(Math.round(1 / prob))}`;
}

/** The top of the heat scale: the uniform level or the largest surprise in the text, whichever is higher, so the scale means the same from text to text. */
export function surpriseTop(tokens: SurpriseToken[], uniform: number): number {
  let top = uniform;
  for (const token of tokens) if (token.loss !== null && token.loss > top) top = token.loss;
  return top > 0 ? top : 1;
}

/** Each token's shade by its surprise; the first (and any token without a loss) drawn as unscored. */
export function surpriseShades(tokens: SurpriseToken[], top: number): TokenShade[] {
  return tokens.map((token) =>
    token.loss === null || token.prob === null
      ? { step: null, note: NOTHING_BEFORE }
      : {
          step: stepOf(token.loss, [0, top]),
          note: `surprise ${formatNats(token.loss)} nats, probability ${formatChance(token.prob)}, rank ${formatCount(token.rank ?? 0)}`,
        },
  );
}

/** The largest change either way between two checkpoints' surprise, for the diverging scale's ends. */
export function changeSize(first: SurpriseToken[], second: SurpriseToken[]): number {
  let size = 0;
  first.forEach((token, index) => {
    const other = second[index];
    if (token.loss !== null && other?.loss != null) size = Math.max(size, Math.abs(other.loss - token.loss));
  });
  return size > 0 ? size : 1;
}

/**
 * Which way a change is counted: later less earlier for two checkpoints of one run,
 * so a token training made easier reads below 0; the other run less this one for two
 * runs. `sign` turns the server's second-less-first into that.
 */
export interface Direction {
  sign: 1 | -1;
  /** The checkpoint counted from, and the one counted to, by name. */
  from: string;
  to: string;
  sameRun: boolean;
}

/** The direction for comparing this checkpoint (`step` of `runId`) with `second`. */
export function directionOf(runId: string, step: number, second: { runId: string; step: number }, otherName: string): Direction {
  if (second.runId !== runId) return { sign: 1, from: `this run at step ${formatCount(step)}`, to: otherName, sameRun: false };
  const earlier = second.step < step;
  const [from, to] = earlier ? [second.step, step] : [step, second.step];
  return { sign: earlier ? -1 : 1, from: `step ${formatCount(from)}`, to: `step ${formatCount(to)}`, sameRun: true };
}

/** Each token's shade by the change in surprise, counted as `direction` says, on the diverging scale. */
export function changeShades(first: SurpriseToken[], second: SurpriseToken[], size: number, direction: Direction): TokenShade[] {
  return first.map((token, index) => {
    const other = second[index];
    if (token.loss === null || other?.loss == null) return { step: null, note: NOTHING_BEFORE };
    const [from, to] = direction.sign === 1 ? [token.loss, other.loss] : [other.loss, token.loss];
    const change = to - from;
    return {
      step: stepOf(change, [-size, size]),
      scale: "diverging",
      note: `change ${formatChange(change)} nats (${formatNats(from)} at ${direction.from}, ${formatNats(to)} at ${direction.to})`,
    };
  });
}

/** The indexes of the `count` most surprising tokens, most surprising first. */
export function hardest(tokens: SurpriseToken[], count = HARDEST): number[] {
  return tokens
    .map((token, index) => ({ index, loss: token.loss }))
    .filter((entry): entry is { index: number; loss: number } => entry.loss !== null)
    .sort((a, b) => b.loss - a.loss || a.index - b.index)
    .slice(0, count)
    .map((entry) => entry.index);
}

function checkpointName(runs: RunInfo[], runId: string, firstRun: string, step: number): string {
  if (runId === firstRun) return `step ${formatCount(step)}`;
  const run = runs.find((one) => one.id === runId);
  return `run ${run ? shortId(run.id) : runId} at step ${formatCount(step)}`;
}

/** What is scored: the address's choice where it can be met, else the training text's opening, else the prompt. */
export function chooseSource(asked: SurpriseSource | null, own: string | null, preview: string | null): SurpriseSource {
  if (asked === "own" && own !== null) return "own";
  if (asked === "prompt") return "prompt";
  return preview ? "training" : "prompt";
}

const SOURCE_NAMES: Record<SurpriseSource, string> = { training: "Training text", prompt: "The prompt", own: "Your own" };
/** The longest text of one's own kept in the address; a longer one is kept only while the page is open. */
export const ADDRESS_CHARS = 2000;

interface Kept {
  longOwn: string | null;
  history: Scored[];
}

interface Scored {
  key: string;
  text: string;
  source: SurpriseSource;
  step: number;
  tokens: number;
  mean: number | null;
}

export interface SurpriseProps {
  run: RunInfo;
  runs: RunInfo[];
  step: number;
  /** The prompt the other panels show, and its token ids when Explore holds it as ids. */
  promptText: string;
  promptIds: number[] | null;
  vocabSize: number;
  blockSize: number;
  /** The address's state (`ssrc`, `stext`, `scmp`) and how to change it. */
  params: ExploreParams;
  update: (changes: Partial<ExploreParams>, replace?: boolean) => void;
}

export function Surprise(props: SurpriseProps) {
  const datasetId = typeof props.run.config.dataset_id === "string" ? props.run.config.dataset_id : null;
  const dataset = useQuery({ ...datasetQuery(datasetId ?? ""), enabled: datasetId !== null, retry: false });
  const preview = dataset.data?.preview?.trim() ? dataset.data.preview : null;
  return (
    <Panel section="surprise" title="Surprise" lede="How unexpected the model found each token of a text: the loss, token by token." topics={["surprise"]}>
      {datasetId !== null && dataset.isPending ? <Loading label="Finding a passage of the training text" /> : <SurpriseBody {...props} preview={preview} />}
    </Panel>
  );
}

interface BodyProps extends SurpriseProps {
  preview: string | null;
}

function SurpriseBody({ run, runs, step, promptText, promptIds, preview, vocabSize, blockSize, params, update }: BodyProps) {
  const noteId = useId();
  // Kept in the query cache rather than in this component, so they outlive the panels
  // being redrawn when the checkpoint changes: a text of one's own too long for the
  // address, and the texts scored so far.
  const client = useQueryClient();
  const keptKey = ["explore", "surprise", "kept", run.id] as const;
  const kept = useQuery({ queryKey: keptKey, queryFn: (): Kept => ({ longOwn: null, history: [] }), staleTime: Infinity, gcTime: Infinity }).data;
  const longOwn = kept?.longOwn ?? null;
  const history = kept?.history ?? [];
  const keep = (change: (old: Kept) => Kept) => client.setQueryData<Kept>(keptKey, (old) => change(old ?? { longOwn: null, history: [] }));
  const setLongOwn = (value: string | null) => keep((old) => ({ ...old, longOwn: value }));
  const own = params.stext ?? longOwn;
  const source = chooseSource(params.ssrc, own, preview);
  const text = source === "own" ? (own as string) : source === "training" ? (preview as string) : promptText;
  // The prompt goes as the panels' own ids where Explore holds them, so the same tokens are scored.
  const input: SurpriseInput = source === "prompt" && promptIds ? { ids: promptIds } : { text };
  const inputKey = "ids" in input ? `ids:${input.ids.join(",")}` : `text:${input.text}`;

  const [draft, setDraft] = useState({ for: inputKey, value: text });
  const shownDraft = draft.for === inputKey ? draft.value : text;
  const [chosenAt, setChosen] = useState<{ key: string; index: number } | null>(null);
  const chosen = chosenAt?.key === inputKey ? chosenAt.index : null;
  const [pageAt, setPage] = useState<{ key: string; page: number } | null>(null);
  const page = pageAt?.key === inputKey ? pageAt.page : 0;

  const wanted = parseCheckpoint(params.scmp);
  const run2 = wanted ? runs.find((one) => one.id === wanted.runId) : undefined;
  const resolved: SecondCheckpoint | null = wanted && run2 ? wanted : null;
  const query = useQuery({ ...surpriseQuery(run.id, step, input, resolved), placeholderData: keepPreviousData });
  const direction = resolved ? directionOf(run.id, step, { runId: resolved.runId, step: resolved.step ?? 0 }, checkpointName(runs, resolved.runId, run.id, resolved.step ?? 0)) : null;

  // Each text scored joins the list, with the checkpoint it was scored at, so texts can be set side by side.
  const data = query.isPlaceholderData ? undefined : query.data;
  useEffect(() => {
    if (!data) return;
    const key = `${step}\u0000${inputKey}`;
    client.setQueryData<Kept>(keptKey, (old) => {
      const list = old?.history ?? [];
      if (list.some((entry) => entry.key === key)) return old;
      const entry: Scored = { key, text: data.tokens.map((one) => one.token.text).join(""), source, step, tokens: data.tokens.length, mean: data.mean_loss };
      return { longOwn: old?.longOwn ?? null, history: [entry, ...list].slice(0, HISTORY) };
    });
    // `keptKey` is fixed by the run, which the inputs already change with.
  }, [data, inputKey, source, step, client]);

  const score = (next: string, nextSource: SurpriseSource) => {
    if (next === "") return;
    if (nextSource === "own") {
      const fits = next.length <= ADDRESS_CHARS;
      setLongOwn(fits ? null : next);
      update({ ssrc: "own", stext: fits ? next : null }, true);
    } else {
      update({ ssrc: nextSource, stext: null }, true);
    }
  };
  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    const value = shownDraft;
    if (value === text && source !== "own") score(value, source);
    else score(value, value === preview ? "training" : value === promptText ? "prompt" : "own");
  };

  const form = (
    <form className="surprise-form" onSubmit={onSubmit}>
      <label className="field">
        <span className="field__label">Text to score</span>
        <textarea
          className="field__input field__input--mono surprise-form__box"
          value={shownDraft}
          rows={4}
          spellCheck={false}
          aria-describedby={noteId}
          onChange={(event) => setDraft({ for: inputKey, value: event.target.value })}
        />
      </label>
      <div className="surprise-form__actions">
        <button type="submit" className="button button--primary" disabled={shownDraft === ""}>
          Score this text
        </button>
        {preview ? (
          <button type="button" className="button" onClick={() => score(preview, "training")}>
            Use the training text's opening
          </button>
        ) : null}
        <button type="button" className="button" onClick={() => score(promptText, "prompt")} disabled={promptText === "" && !promptIds}>
          Use the prompt
        </button>
      </div>
      <p className="explore-panel__note" id={noteId}>
        {preview
          ? "It starts with the first 500 characters of the run's dataset, almost all of which is training text (the last tenth of each file is held back for validation, so a dataset of short files can have some validation text here). Paste text of your own to set against it."
          : "The run's dataset is not in the lab any more, so it starts with the prompt. Paste any text to score it."}{" "}
        Up to 20,000 tokens at once; 10,000 when comparing two checkpoints.
        {source === "prompt" && promptIds ? " The prompt is scored as the token ids the panels above read." : ""}
        {source === "own" && params.stext === null ? ` A text longer than ${formatCount(ADDRESS_CHARS)} characters is not kept in the page's address.` : ""}
      </p>
    </form>
  );

  const compare = (
    <fieldset className="surprise-compare">
      <legend className="explore-panel__subtitle">Compare with another checkpoint</legend>
      <div className="explore-pickers">
        <CheckpointPicker
          runs={runs}
          run={run2}
          step={resolved?.step ?? null}
          runLabel="Second run"
          stepLabel="Second checkpoint"
          placeholder="No comparison"
          onChange={(id, at) => {
            const other = runs.find((one) => one.id === id);
            if (!other) return;
            // The same run: its earliest checkpoint, so the first comparison is the whole of training; another run: its latest.
            const chosenStep = at ?? (id === run.id ? savedSteps(other)[0] : chooseStep(other, null));
            if (chosenStep === undefined || chosenStep === null) return;
            update({ scmp: `${id}:${chosenStep}` }, true);
          }}
        />
        {resolved ? (
          <button type="button" className="button button--small" onClick={() => update({ scmp: null }, true)}>
            Stop comparing
          </button>
        ) : null}
      </div>
    </fieldset>
  );

  let result;
  if (query.isPending) result = <Loading label="Scoring every token of the text" />;
  else if (query.isError) result = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  else
    result = (
      <SurpriseResultView
        result={query.data}
        stale={query.isPlaceholderData}
        vocabSize={vocabSize}
        blockSize={blockSize}
        chosen={chosen}
        onChoose={(index) => {
          setChosen({ key: inputKey, index });
          setPage({ key: inputKey, page: Math.floor(index / PAGE_TOKENS) });
        }}
        page={page}
        onPage={(next) => setPage({ key: inputKey, page: next })}
        firstName={checkpointName(runs, run.id, run.id, step)}
        secondName={resolved ? checkpointName(runs, resolved.runId, run.id, resolved.step ?? 0) : null}
        direction={direction}
      />
    );

  return (
    <div className="surprise">
      {form}
      {compare}
      {result}
      <ReproduceThis
        name="surprise"
        request={data && data.tokens.length > 1 ? {
          run_id: run.id, step, ids: data.tokens.map((one) => one.token.id), selected: chosen,
          ...(resolved ? { run2: resolved.runId, step2: resolved.step } : {}),
        } : null}
        emptyReason="Score a passage of at least two tokens to reproduce its surprise."
      />
      {history.length > 1 ? <History history={history} onScore={score} /> : null}
    </div>
  );
}

function History({ history, onScore }: { history: Scored[]; onScore: (text: string, source: SurpriseSource) => void }) {
  return (
    <section className="surprise__history">
      <h3 className="explore-panel__subtitle">Texts scored here</h3>
      <p className="explore-panel__note">
        A gap between two texts is not a measure of memorising on its own: texts that differ in style, topic or length score differently too. The fair test is text
        held back from the same files (the validation split), which this panel cannot fetch yet.
      </p>
      <TableScroll label="Texts scored here, with their mean surprise">
        <table className="data-table">
          <caption className="visually-hidden">Texts scored here, newest first, with their mean surprise</caption>
          <thead>
            <tr>
              <th scope="col">Text</th>
              <th scope="col">From</th>
              <th scope="col" className="data-table__num">
                Checkpoint
              </th>
              <th scope="col" className="data-table__num">
                Tokens
              </th>
              <th scope="col" className="data-table__num">
                Mean surprise
              </th>
              <th scope="col">
                <span className="visually-hidden">Score again</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {history.map((entry) => (
              <tr key={entry.key}>
                <td className="data-table__mono surprise__history-text">{entry.text.slice(0, 60)}</td>
                <td>{SOURCE_NAMES[entry.source]}</td>
                <td className="data-table__num">step {formatCount(entry.step)}</td>
                <td className="data-table__num">{formatCount(entry.tokens)}</td>
                <td className="data-table__num">{entry.mean === null ? "–" : `${formatNats(entry.mean)} nats`}</td>
                <td>
                  <button type="button" className="button button--small" onClick={() => onScore(entry.text, entry.source)}>
                    Open
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
    </section>
  );
}

interface ResultProps {
  result: SurpriseResult;
  stale: boolean;
  vocabSize: number;
  blockSize: number;
  chosen: number | null;
  onChoose: (index: number) => void;
  page: number;
  onPage: (page: number) => void;
  firstName: string;
  secondName: string | null;
  direction: Direction | null;
}

function SurpriseResultView({ result, stale, vocabSize, blockSize, chosen, onChoose, page, onPage, firstName, secondName, direction }: ResultProps) {
  const { tokens, second } = result;
  const n = tokens.length;
  const comparing = second !== null;
  const top = surpriseTop(tokens, result.uniform_loss);
  const size = second ? changeSize(tokens, second) : 1;
  const shades = second && direction ? changeShades(tokens, second, size, direction) : surpriseShades(tokens, top);
  const meanChange = result.difference_mean === null || !direction ? null : direction.sign * result.difference_mean;
  const pages = Math.max(1, Math.ceil(n / PAGE_TOKENS));
  const shownPage = Math.min(page, pages - 1);
  const start = shownPage * PAGE_TOKENS;
  const end = Math.min(n, start + PAGE_TOKENS);
  const marks: Record<number, TokenMark> = {};
  for (const index of result.unknown) if (index >= start && index < end) marks[index - start] = "unknown";
  const selected = chosen !== null && chosen >= start && chosen < end ? chosen - start : undefined;
  const mean = result.mean_loss;

  const series = [
    { name: firstName, points: tokens.flatMap((token, index) => (token.loss === null ? [] : [{ x: index + 1, y: token.loss }])) },
  ];
  if (second && secondName) {
    const name = secondName === firstName ? `${secondName} (comparison)` : secondName;
    series.push({ name, points: second.flatMap((token, index) => (token.loss === null ? [] : [{ x: index + 1, y: token.loss }])) });
  }
  // Short labels, written beside the plot where the data cannot hide them; the facts above give them in full.
  const references = [{ y: result.uniform_loss, label: `uniform ${formatNats(result.uniform_loss)}` }];
  if (mean !== null) references.push({ y: mean, label: `mean ${formatNats(mean)}` });
  if (comparing && result.second_mean_loss !== null) references.push({ y: result.second_mean_loss, label: `2nd mean ${formatNats(result.second_mean_loss)}` });

  const hard = hardest(tokens);

  return (
    <div className={stale ? "surprise__result surprise__result--stale" : "surprise__result"} aria-busy={stale}>
      <dl className="facts">
        <div>
          <dt>Mean surprise: this is the loss</dt>
          <dd className="num">{mean === null ? "–" : `${formatNats(mean)} nats = ${formatNats(mean / LN2)} bits`}</dd>
        </div>
        <div>
          <dt>Perplexity, e to the mean</dt>
          <dd className="num">{result.perplexity === null ? "–" : formatValue(result.perplexity)}</dd>
        </div>
        <div>
          <dt>Uniform guess, ln V</dt>
          <dd className="num">
            ln {formatCount(vocabSize)} = {formatNats(result.uniform_loss)} nats
          </dd>
        </div>
        <div>
          <dt>Tokens scored</dt>
          <dd className="num">
            {formatCount(Math.max(0, n - 1))} of {formatCount(n)}
          </dd>
        </div>
        {comparing ? (
          <>
            <div>
              <dt>Mean at the second checkpoint</dt>
              <dd className="num">{result.second_mean_loss === null ? "–" : `${formatNats(result.second_mean_loss)} nats`}</dd>
            </div>
            <div>
              <dt>Change in the mean, {direction ? `${direction.to} less ${direction.from}` : ""}</dt>
              <dd className="num">{meanChange === null ? "–" : `${formatChange(meanChange)} nats`}</dd>
            </div>
          </>
        ) : null}
      </dl>
      {mean === null ? <p className="explore-panel__note">A text of one token has nothing to score: no token came before it to predict it from.</p> : null}
      {mean !== null && mean > result.uniform_loss ? (
        <p className="explore-panel__note">
          The mean is above the uniform level: on this text the model does worse than spreading its probability evenly over every token.
        </p>
      ) : null}

      <ul className="surprise__notes">
        <li>
          {result.windows > 1
            ? `The text is longer than the model's context of ${formatCount(blockSize)} tokens, so it was read in ${formatCount(result.windows)} windows of ${formatCount(blockSize)} tokens starting every ${formatCount(result.stride)}; each token is scored from the earliest window that holds it, so every token after the first ${formatCount(blockSize)} sees at least ${formatCount(result.stride)} tokens before it.`
            : `The whole text fits in the model's context of ${formatCount(blockSize)} tokens, so it was read in one go.`}{" "}
          Every token is scored; nothing was cut.
        </li>
        {result.unknown.length > 0 ? (
          <li>
            {formatCount(result.unknown.length)} {result.unknown.length === 1 ? "token is" : "tokens are"} the tokeniser's unknown token (marked), for characters it never
            saw: the model is scored on predicting the unknown token there, not the character.
          </li>
        ) : null}
        {comparing && result.same_windows === false ? (
          <li>
            The two models have different context lengths, so they read the text in different windows ({formatCount(result.windows)} and{" "}
            {formatCount(result.second_windows ?? 0)}): part of a change can come from how much each saw before a token, not only from what it learnt.
          </li>
        ) : null}
        {comparing && result.second_compared_by === "vocab_size" ? (
          <li>
            The lab could check only that the two models' vocabularies are the same size, not that they cut text into the same tokens: a change is meaningful only if
            they do.
          </li>
        ) : null}
      </ul>

      <div className="surprise__legend">
        {comparing ? (
          <HeatLegend
            domain={[-size, size]}
            scale="diverging"
            format={formatChange}
            caption={
              direction?.sameRun
                ? `change in surprise, in nats: ${direction.to}'s less ${direction.from}'s; below 0, training made the token less surprising`
                : `change in surprise, in nats: ${direction?.to ?? "the second checkpoint"}'s less ${direction?.from ?? "this one"}'s; below 0, ${direction?.to ?? "the second"} found the token less surprising`
            }
          />
        ) : (
          <HeatLegend
            domain={[0, top]}
            format={formatNats}
            caption={`surprise in nats, stronger colour for more; as a probability, from 100% at 0 down to ${formatChance(Math.exp(-top))} at ${formatNats(top)}`}
          />
        )}
        <span className="surprise__legend-none">
          <span className="token token--heat token--unscored surprise__swatch" aria-hidden="true" /> the first token: nothing to predict it from
        </span>
      </div>

      {pages > 1 ? (
        <div className="surprise__pager" role="group" aria-label="Pages of tokens">
          <button type="button" className="button button--small" onClick={() => onPage(shownPage - 1)} disabled={shownPage === 0}>
            Previous tokens
          </button>
          <span className="num">
            Tokens {formatCount(start + 1)}–{formatCount(end)} of {formatCount(n)}
          </span>
          <button type="button" className="button button--small" onClick={() => onPage(shownPage + 1)} disabled={shownPage === pages - 1}>
            Next tokens
          </button>
        </div>
      ) : null}
      <TokenStrip
        tokens={tokens.slice(start, end).map((one) => one.token)}
        shades={shades.slice(start, end)}
        marks={marks}
        selected={selected}
        onSelect={(index) => onChoose(start + index)}
        showIds={false}
        label={comparing ? "Tokens of the text, shaded by the change in surprise" : "Tokens of the text, shaded by surprise"}
      />

      {chosen !== null && tokens[chosen] ? <Chosen index={chosen} token={tokens[chosen]} other={second?.[chosen] ?? null} otherName={secondName} direction={direction} /> : (
        <p className="explore-panel__note">Choose a token to see the probability the model gave it, its rank and what it expected instead.</p>
      )}

      <div className="surprise__views">
        <section className="surprise__chart">
          <h3 className="explore-panel__subtitle">Surprise at every token</h3>
          <LineChart series={series} xLabel="Token" yLabel="Surprise (nats)" references={references} referenceLabelsAside height={200} formatY={formatNats} />
        </section>
        <section className="surprise__hardest">
          <h3 className="explore-panel__subtitle">The most surprising tokens, in nats</h3>
          <BarList
            label="The most surprising tokens, most surprising first, in nats"
            items={hard.map((index) => ({
              key: index,
              label: (
                <>
                  <code>{exactText(tokens[index]?.token.text ?? "")}</code> <span className="surprise__at">token {formatCount(index + 1)}</span>
                </>
              ),
              value: tokens[index]?.loss ?? null,
            }))}
            format={formatNats}
            onSelect={(row) => {
              const index = hard[row];
              if (index !== undefined) onChoose(index);
            }}
            selected={chosen !== null ? hard.indexOf(chosen) : undefined}
            empty="No token has a surprise yet: the text needs at least two tokens."
          />
        </section>
      </div>
    </div>
  );
}

interface ChosenProps {
  index: number;
  token: SurpriseToken;
  other: SurpriseToken | null;
  otherName: string | null;
  direction: Direction | null;
}

function Chosen({ index, token, other, otherName, direction }: ChosenProps) {
  const name = exactText(token.token.text);
  if (token.loss === null || token.prob === null) {
    return (
      <p className="surprise__chosen" aria-live="polite">
        Token {formatCount(index + 1)}, <code>{name}</code>, is the first: {NOTHING_BEFORE}.
      </p>
    );
  }
  const guess = token.expected ? exactText(token.expected.text) : "?";
  const right = token.rank === 1;
  return (
    <div className="surprise__chosen" aria-live="polite">
      <p>
        Token {formatCount(index + 1)}, <code>{name}</code>: the model gave it <span className="num">{formatChance(token.prob)}</span>, a surprise of{" "}
        <span className="num">{formatNats(token.loss)}</span> nats ({formatNats(token.loss / LN2)} bits).{" "}
        {right ? (
          <>It was the model's top guess.</>
        ) : (
          <>
            It came <span className="num">{formatCount(token.rank ?? 0)}</span>
            {ordinal(token.rank ?? 0)} among its guesses; it expected <code>{guess}</code>.
          </>
        )}{" "}
        It saw {formatCount(token.context)} {token.context === 1 ? "token" : "tokens"} before it.
      </p>
      {other && other.loss !== null && other.prob !== null ? (
        <p>
          At {otherName ?? "the second checkpoint"}: <span className="num">{formatChance(other.prob)}</span>, a surprise of{" "}
          <span className="num">{formatNats(other.loss)}</span> nats (a change of {formatChange((direction?.sign ?? 1) * (other.loss - token.loss))}
          {direction ? `, ${direction.to} less ${direction.from}` : ""}), rank <span className="num">{formatCount(other.rank ?? 0)}</span>
          {other.expected && other.rank !== 1 ? (
            <>
              , expecting <code>{exactText(other.expected.text)}</code>
            </>
          ) : null}
          .
        </p>
      ) : null}
    </div>
  );
}

/** The suffix of an English ordinal: 1st, 2nd, 3rd, 4th, 11th, 22nd. */
function ordinal(value: number): string {
  const tens = value % 100;
  if (tens >= 11 && tens <= 13) return "th";
  return ["th", "st", "nd", "rd"][value % 10] ?? "th";
}
