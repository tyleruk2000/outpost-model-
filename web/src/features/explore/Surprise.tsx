/**
 * Surprise: how unexpected the model found each token of a text
 * (`POST /api/inspect/surprise`), which is the loss, token by token.
 *
 * - A local validation sample by default, with the training split, exact prompt or
 *   an entered passage available for comparison.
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

import { Explained } from "../../components/ControlHelp";
import { useQuery, useQueryClient } from "@tanstack/react-query";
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
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { exactText, spokenText, type TokenMark, type TokenShade, TokenStrip } from "../../components/TokenStrip";
import { ApiError } from "../../api/client";
import { CheckpointPicker } from "./CheckpointPicker";
import { Panel } from "./Panel";
import { shortId } from "../../api/runQueries";
import { type SurpriseInput, splitSampleQuery, surpriseQuery } from "./queries";
import { type ExploreParams, parseCheckpoint, savedSteps, type SurpriseSource } from "./state";
import "./surprise.css";
import { partNumber, positionRange } from "../../components/partNumbers";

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

const SOURCE_NAMES: Record<SurpriseSource, string> = { validation: "Validation text", training: "Training text", prompt: "The prompt", own: "Your own", history: "Scored passage" };
/** The longest text of one's own kept in the address; a longer one is kept only while the page is open. */
export const ADDRESS_CHARS = 2000;

interface Kept {
  longOwn: string | null;
  history: Scored[];
  opened?: Scored;
}

interface Scored {
  key: string;
  text: string;
  source: Exclude<SurpriseSource, "history">;
  step: number;
  ids: number[];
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
  return (
    <Panel section="surprise" title="Surprise" lede="How unexpected the model found each token of a text: the loss, token by token." topics={["surprise"]}>
      <SurpriseBody {...props} />
    </Panel>
  );
}

function SurpriseBody({ run, runs, step, promptText, promptIds, vocabSize, blockSize, params, update }: SurpriseProps) {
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
  const datasetId = typeof run.config.dataset_id === "string" ? run.config.dataset_id : null;
  const opened = params.ssrc === "history" ? kept?.opened : undefined;
  const unavailableChoice = (params.ssrc === "own" && own === null) || (params.ssrc === "history" && !opened);
  const requested = unavailableChoice ? "validation" : params.ssrc ?? "validation";
  const firstAvailable = savedSteps(run).includes(step);
  const wantsSample = requested === "validation" || requested === "training";
  const sample = useQuery({
    ...splitSampleQuery(datasetId ?? "", requested === "training" ? "train" : "val"),
    enabled: firstAvailable && wantsSample && datasetId !== null,
    retry: false,
  });
  const missing = datasetId === null || (sample.error instanceof ApiError && sample.error.code === "dataset_not_found");
  const source = wantsSample && missing ? "prompt" : requested;
  const usingSample = source === "validation" || source === "training";
  const text = opened?.text ?? (usingSample ? sample.data?.text ?? "" : source === "own" ? own ?? "" : promptText);
  // The prompt goes as the panels' own ids where Explore holds them, so the same tokens are scored.
  const exactIds = opened?.ids ?? (source === "prompt" ? promptIds : null);
  const input: SurpriseInput = exactIds ? { ids: exactIds } : { text };
  const inputKey = "ids" in input ? `ids:${input.ids.join(",")}` : `text:${input.text}`;

  const [draft, setDraft] = useState<{ for: string; value: string } | null>(null);
  const shownDraft = draft?.for === inputKey ? draft.value : text;
  const [chosenAt, setChosen] = useState<{ key: string; index: number } | null>(null);
  const chosen = chosenAt?.key === inputKey ? chosenAt.index : null;
  const [pageAt, setPage] = useState<{ key: string; page: number } | null>(null);
  const page = pageAt?.key === inputKey ? pageAt.page : 0;

  const wanted = parseCheckpoint(params.scmp);
  const comparable = runs.filter(one => !(one.archived && one.archive_connected === false)).map(one =>
    one.id === run.id ? { ...one, steps_available: savedSteps(one).filter(at => at !== step) } : one);
  const run2 = wanted ? comparable.find(one => one.id === wanted.runId && savedSteps(one).includes(wanted.step)) : undefined;
  const resolved = wanted && run2 ? wanted : null;
  const canScore = firstAvailable && (!usingSample || (!sample.isError && sample.data !== undefined && text !== ""));
  const query = useQuery({ ...surpriseQuery(run.id, step, input, resolved), enabled: canScore });
  const direction = resolved ? directionOf(run.id, step, resolved, checkpointName(runs, resolved.runId, run.id, resolved.step)) : null;

  // Each text scored joins the list, with the checkpoint it was scored at, so texts can be set side by side.
  const data = canScore ? query.data : undefined;
  useEffect(() => {
    const origin = source === "history" ? opened?.source : source;
    if (!data || !origin) return;
    const ids = data.tokens.map(one => one.token.id);
    const key = JSON.stringify([step, origin, text, ids]);
    client.setQueryData<Kept>(keptKey, (old) => {
      const list = old?.history ?? [];
      if (list.some((entry) => entry.key === key)) return old;
      const entry: Scored = { key, text, source: origin, step, ids, mean: data.mean_loss };
      return { ...old, longOwn: old?.longOwn ?? null, history: [entry, ...list].slice(0, HISTORY) };
    });
    // `keptKey` is fixed by the run, which the inputs already change with.
  }, [data, text, source, opened, step, run.id, client]);

  const score = (next: string, nextSource: SurpriseSource) => {
    if (next === "" && nextSource === "own") return;
    setDraft(null);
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
    else score(value, "own");
  };

  const form = (
    <form className="surprise-form" onSubmit={onSubmit}>
      <Explained id="explore.surprise.text">
        {control => <label className="field">
          <span className="field__label">Text to score</span>
          <textarea
            {...control}
            className="field__input field__input--mono surprise-form__box"
            value={shownDraft}
            rows={4}
            spellCheck={false}
            aria-describedby={`${control["aria-describedby"]} ${noteId}`}
            onChange={(event) => setDraft({ for: inputKey, value: event.target.value })}
          />
        </label>}
      </Explained>
      <div className="surprise-form__actions">
        <Explained action="explore.surprise.score">
          {control => <button {...control} type="submit" className="button button--primary" disabled={shownDraft === ""}>
            Score this text
          </button>}
        </Explained>
        {datasetId !== null && !missing ? (
          <>
            <Explained action="explore.surprise.use_validation">
              {control => <button {...control} type="button" className="button" onClick={() => score("", "validation")}>Use the validation text's opening</button>}
            </Explained>
            <Explained action="explore.surprise.use_training">
              {control => <button {...control} type="button" className="button" onClick={() => score("", "training")}>Use the training text's opening</button>}
            </Explained>
          </>
        ) : null}
        <Explained action="explore.surprise.use_prompt">
          {control => <button {...control} type="button" className="button" onClick={() => score(promptText, "prompt")} disabled={promptText === "" && !promptIds}>
            Use the prompt
          </button>}
        </Explained>
      </div>
      <p className="explore-panel__note" id={noteId}>
        {params.ssrc === "history" && !opened ? "The previously scored passage is no longer in this visit’s history. " : ""}
        {opened ? `This passage uses its previously scored token ids at the selected checkpoint. Original source: ${SOURCE_NAMES[opened.source]}. ` : ""}
        {missing && wantsSample ? "The run's dataset is not in the lab any more or was never recorded, so the prompt is selected. " : ""}
        {usingSample && sample.data && !sample.isError
          ? `${SOURCE_NAMES[source]} from dataset ${sample.data.dataset_id}. ${sample.data.truncated ? "The first" : "All"} ${formatCount([...sample.data.text].length)} characters of the stored ${source} split. `
          : `Selected source: ${SOURCE_NAMES[source]}. `}
        Paste your own passage and choose Score this text.{" "}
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
          runs={comparable}
          run={run2}
          step={resolved?.step ?? null}
          runLabel="Second run"
          stepLabel="Second checkpoint"
          placeholder="No comparison"
          onChange={(id, at) => {
            const other = comparable.find((one) => one.id === id);
            if (!other) return;
            // The same run: its earliest checkpoint, so the first comparison is the whole of training; another run: its latest.
            const chosenStep = at ?? (id === run.id ? savedSteps(other)[0] : savedSteps(other).at(-1));
            if (chosenStep === undefined || chosenStep === null) return;
            update({ scmp: `${id}:${chosenStep}` }, true);
          }}
        />
        {resolved ? (
          <Explained action="explore.surprise.stop_comparing">
            {control => <button {...control} type="button" className="button button--small" onClick={() => update({ scmp: null }, true)}>
              Stop comparing
            </button>}
          </Explained>
        ) : null}
      </div>
    </fieldset>
  );

  let result;
  if (!firstAvailable) result = <p className="note">This saved step is no longer available. Choose another checkpoint.</p>;
  else if (usingSample && sample.isError) result = <ErrorState error={sample.error} retry={() => void sample.refetch()} />;
  else if (usingSample && sample.isPending) result = <Loading label={`Reading the ${source} split`} />;
  else if (usingSample && text === "") result = <p className="note">This split is empty. Choose another source or enter a passage.</p>;
  else if (query.isPending) result = <Loading label="Scoring every token of the text" />;
  else if (query.isError) result = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  else
    result = (
      <SurpriseResultView
        result={query.data}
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
        secondName={resolved ? checkpointName(runs, resolved.runId, run.id, resolved.step) : null}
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
      {history.length > 1 ? <History history={history} onOpen={entry => {
        setDraft(null);
        keep(old => ({ ...old, opened: entry }));
        update({ ssrc: "history", stext: null }, true);
      }} /> : null}
    </div>
  );
}

function History({ history, onOpen }: { history: Scored[]; onOpen: (entry: Scored) => void }) {
  const rowId = useId();
  return (
    <section className="surprise__history">
      <h3 className="explore-panel__subtitle">Texts scored here</h3>
      <p className="explore-panel__note">
        A gap between two texts is not a measure of memorising on its own: texts that differ in style, topic or length score differently too. The fair test is text
        held back from the same files. Compare the training and validation samples under the same checkpoint.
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
            {history.map((entry, index) => (
              <tr key={entry.key}>
                <td className="data-table__mono surprise__history-text" id={`${rowId}-text-${index}`}>{entry.text.slice(0, 60)}</td>
                <td>{SOURCE_NAMES[entry.source]}</td>
                <td className="data-table__num">step {formatCount(entry.step)}</td>
                <td className="data-table__num">{formatCount(entry.ids.length)}</td>
                <td className="data-table__num">{entry.mean === null ? "–" : `${formatNats(entry.mean)} nats`}</td>
                <td>
                  <span hidden id={`${rowId}-open-${index}`}>Open</span>
                  <Explained action="explore.surprise.open_history">
                    {control => <button {...control} type="button" className="button button--small"
                      aria-labelledby={`${rowId}-open-${index} ${rowId}-text-${index}`} onClick={() => onOpen(entry)}>
                      Open
                    </button>}
                  </Explained>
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

function SurpriseResultView({ result, vocabSize, blockSize, chosen, onChoose, page, onPage, firstName, secondName, direction }: ResultProps) {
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
    { name: firstName, points: tokens.flatMap((token, index) => (token.loss === null ? [] : [{ x: index, y: token.loss }])) },
  ];
  if (second && secondName) {
    const name = secondName === firstName ? `${secondName} (comparison)` : secondName;
    series.push({ name, points: second.flatMap((token, index) => (token.loss === null ? [] : [{ x: index, y: token.loss }])) });
  }
  // Short labels, written beside the plot where the data cannot hide them; the facts above give them in full.
  const references = [{ y: result.uniform_loss, label: `uniform ${formatNats(result.uniform_loss)}` }];
  if (mean !== null) references.push({ y: mean, label: `mean ${formatNats(mean)}` });
  if (comparing && result.second_mean_loss !== null) references.push({ y: result.second_mean_loss, label: `2nd mean ${formatNats(result.second_mean_loss)}` });

  const hard = hardest(tokens);
  const example = hard[0];

  return (
    <div className="surprise__result">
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
            ? `The text was read in ${formatCount(result.windows)} overlapping windows of ${formatCount(blockSize)} tokens. The last window ends at the last token. Each scored token uses the first window that contains it.`
            : `The whole text fits in the model's context of ${formatCount(blockSize)} tokens, so it was read in one go.`}{" "}
          The scoring windows cover the full passage. The first token has no preceding context to score it from.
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
          <button type="button" className="button button--small" data-no-explain="paging" onClick={() => onPage(shownPage - 1)} disabled={shownPage === 0}>
            Previous tokens
          </button>
          <span className="num">
            Tokens {partNumber(start)}–{partNumber(end - 1)} of {positionRange(n)}
          </span>
          <button type="button" className="button button--small" data-no-explain="paging" onClick={() => onPage(shownPage + 1)} disabled={shownPage === pages - 1}>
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
        explain="explore.surprise.token"
        showIds={false}
        label="Tokens of the text"
        qualifier={comparing ? "shaded by the change in surprise" : "shaded by surprise"}
      />

      {chosen !== null && tokens[chosen] ? <Chosen index={chosen} token={tokens[chosen]} other={second?.[chosen] ?? null} otherName={secondName} direction={direction} /> : (
        <p className="explore-panel__note">
          Choose a token to see the probability the model gave it, its rank and what it expected instead.
          {example !== undefined && tokens[example] ? <> <SurpriseByHand token={tokens[example]!} index={example} /></> : null}
        </p>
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
                  <code>{spokenText(tokens[index]?.token.text ?? "")}</code> <span className="surprise__at">token {formatCount(index)}</span>
                </>
              ),
              value: tokens[index]?.loss ?? null,
            }))}
            format={formatNats}
            noExplain="selection"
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
        Token {formatCount(index)}, <code>{name}</code>, is the first: {NOTHING_BEFORE}.
      </p>
    );
  }
  const guess = token.expected ? exactText(token.expected.text) : "?";
  const right = token.rank === 1;
  return (
    <div className="surprise__chosen" aria-live="polite">
      <p>
        Token {formatCount(index)}, <code>{name}</code>: the model gave it <span className="num">{formatChance(token.prob)}</span>, a surprise of{" "}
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
      <p className="surprise__worked">
        <SurpriseByHand token={token} />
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

/** A probability written plainly to four significant figures, for a sum done by hand: 0.05234. */
export function plainProbability(prob: number): string {
  return String(Number(prob.toPrecision(4)));
}

/**
 * The worked sum behind one token's surprise. `inspect/surprise.py` sends the loss
 * −log p and the probability as exp(−loss), so the two always agree.
 * With `index`, it is introduced as an example (the most surprising token).
 */
export function SurpriseByHand({ token, index }: { token: SurpriseToken; index?: number }) {
  if (token.loss === null || token.prob === null) return null;
  const sum = <><span className="num">−ln {plainProbability(token.prob)} = {formatNats(token.loss)}</span> <GlossaryTerm term="nat">nats</GlossaryTerm></>;
  if (index === undefined) {
    return <>Surprise is minus the natural log of the probability: {sum}. A certain guess (100%) would score 0.</>;
  }
  return (
    <>
      For example, the most surprising, token {formatCount(index)} <code>{spokenText(token.token.text)}</code>: the model gave it{" "}
      <span className="num">{formatChance(token.prob)}</span>, and minus the natural log of that is {sum}.
    </>
  );
}

/** The suffix of an English ordinal: 1st, 2nd, 3rd, 4th, 11th, 22nd. */
function ordinal(value: number): string {
  const tens = value % 100;
  if (tens >= 11 && tens <= 13) return "th";
  return ["th", "st", "nd", "rd"][value % 10] ?? "th";
}
