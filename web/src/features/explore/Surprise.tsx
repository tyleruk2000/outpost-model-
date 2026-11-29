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

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { type FormEvent, useEffect, useId, useState } from "react";
import type { RunInfo, SurpriseResult, SurpriseToken } from "../../api/types";
import { BarList } from "../../components/BarList";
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
import { type SecondCheckpoint, surpriseQuery } from "./queries";
import { chooseStep } from "./state";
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

/** Each token's shade by the change in surprise (the second's less the first's), on the diverging scale. */
export function changeShades(first: SurpriseToken[], second: SurpriseToken[], size: number): TokenShade[] {
  return first.map((token, index) => {
    const other = second[index];
    if (token.loss === null || other?.loss == null) return { step: null, note: NOTHING_BEFORE };
    const change = other.loss - token.loss;
    return {
      step: stepOf(change, [-size, size]),
      scale: "diverging",
      note: `change ${formatChange(change)} nats (${formatNats(token.loss)} here, ${formatNats(other.loss)} at the second checkpoint)`,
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
  return `run ${run ? run.id.slice(0, 6) : runId} at step ${formatCount(step)}`;
}

/** Where a text came from, for the list of those scored. */
type Source = "training" | "prompt" | "own";
const SOURCE_NAMES: Record<Source, string> = { training: "Training text", prompt: "The prompt", own: "Your own" };

interface Scored {
  text: string;
  source: Source;
  tokens: number;
  mean: number | null;
}

export interface SurpriseProps {
  run: RunInfo;
  runs: RunInfo[];
  step: number;
  /** The prompt the other panels show: the text box's default when the dataset is gone. */
  promptText: string;
  vocabSize: number;
  blockSize: number;
}

export function Surprise({ run, runs, step, promptText, vocabSize, blockSize }: SurpriseProps) {
  const datasetId = typeof run.config.dataset_id === "string" ? run.config.dataset_id : null;
  const dataset = useQuery({ ...datasetQuery(datasetId ?? ""), enabled: datasetId !== null, retry: false });
  const preview = dataset.data?.preview?.trim() ? dataset.data.preview : null;

  let content;
  if (datasetId !== null && dataset.isPending) content = <Loading label="Finding a passage of the training text" />;
  else
    content = (
      <SurpriseBody key={`${run.id}:${step}`} run={run} runs={runs} step={step} promptText={promptText} preview={preview} vocabSize={vocabSize} blockSize={blockSize} />
    );
  return (
    <Panel
      section="surprise"
      title="Surprise"
      lede="How unexpected the model found each token of a text: the loss, token by token."
      topics={["surprise"]}
    >
      {content}
    </Panel>
  );
}

interface BodyProps extends SurpriseProps {
  preview: string | null;
}

function SurpriseBody({ run, runs, step, promptText, preview, vocabSize, blockSize }: BodyProps) {
  const noteId = useId();
  const initial: { text: string; source: Source } = preview ? { text: preview, source: "training" } : { text: promptText, source: "prompt" };
  const [draft, setDraft] = useState(initial.text);
  const [submitted, setSubmitted] = useState(initial);
  const [second, setSecond] = useState<SecondCheckpoint | null>(null);
  const [chosen, setChosen] = useState<number | null>(null);
  const [page, setPage] = useState(0);
  const [history, setHistory] = useState<Scored[]>([]);

  const run2 = second ? runs.find((one) => one.id === second.runId) : undefined;
  const step2 = run2 && second ? chooseStep(run2, second.step) : null;
  const resolved: SecondCheckpoint | null = second && step2 !== null ? { runId: second.runId, step: step2 } : null;
  const query = useQuery({ ...surpriseQuery(run.id, step, submitted.text, resolved), placeholderData: keepPreviousData });

  // Each new text scored joins the list, so a training passage and one's own can be set side by side.
  const data = query.isPlaceholderData ? undefined : query.data;
  useEffect(() => {
    if (!data) return;
    setHistory((list) => {
      if (list.some((entry) => entry.text === submitted.text)) return list;
      return [{ text: submitted.text, source: submitted.source, tokens: data.tokens.length, mean: data.mean_loss }, ...list].slice(0, HISTORY);
    });
  }, [data, submitted]);

  const score = (text: string, source: Source) => {
    if (text === "") return;
    setDraft(text);
    setSubmitted({ text, source });
    setChosen(null);
    setPage(0);
  };
  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    const source: Source = draft === preview ? "training" : draft === promptText ? "prompt" : "own";
    score(draft, source);
  };

  const form = (
    <form className="surprise-form" onSubmit={onSubmit}>
      <label className="field">
        <span className="field__label">Text to score</span>
        <textarea
          className="field__input field__input--mono surprise-form__box"
          value={draft}
          rows={4}
          spellCheck={false}
          aria-describedby={noteId}
          onChange={(event) => setDraft(event.target.value)}
        />
      </label>
      <div className="surprise-form__actions">
        <button type="submit" className="button button--primary" disabled={draft === ""}>
          Score this text
        </button>
        {preview ? (
          <button type="button" className="button" onClick={() => score(preview, "training")}>
            Use the training text's opening
          </button>
        ) : null}
        <button type="button" className="button" onClick={() => score(promptText, "prompt")} disabled={promptText === ""}>
          Use the prompt
        </button>
      </div>
      <p className="explore-panel__note" id={noteId}>
        {preview
          ? "It starts with the first 500 characters of the run's dataset, which are part of its training text (only the last tenth of each file is held back for validation). Paste text of your own to set against it."
          : "The run's dataset is not in the lab any more, so it starts with the prompt. Paste any text to score it."}{" "}
        Up to 20,000 tokens at once; 10,000 when comparing two checkpoints.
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
          step={step2}
          runLabel="Second run"
          stepLabel="Second checkpoint"
          placeholder="No comparison"
          onChange={(id, at) => {
            if (id === "") return;
            // The same run: its earliest checkpoint, so the first comparison is the whole of training.
            const other = runs.find((one) => one.id === id);
            const start = at ?? (id === run.id ? (other?.checkpoints[0] ?? null) : null);
            setSecond({ runId: id, step: start });
          }}
        />
        {second ? (
          <button type="button" className="button button--small" onClick={() => setSecond(null)}>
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
          setChosen(index);
          setPage(Math.floor(index / PAGE_TOKENS));
        }}
        page={page}
        onPage={setPage}
        firstName={checkpointName(runs, run.id, run.id, step)}
        secondName={resolved ? checkpointName(runs, resolved.runId, run.id, resolved.step ?? 0) : null}
      />
    );

  return (
    <div className="surprise">
      {form}
      {compare}
      {result}
      {history.length > 1 ? <History history={history} onScore={score} /> : null}
    </div>
  );
}

function History({ history, onScore }: { history: Scored[]; onScore: (text: string, source: Source) => void }) {
  return (
    <section className="surprise__history">
      <h3 className="explore-panel__subtitle">Texts scored here</h3>
      <TableScroll label="Texts scored here, with their mean surprise">
        <table className="data-table">
          <caption className="visually-hidden">Texts scored here, newest first, with their mean surprise</caption>
          <thead>
            <tr>
              <th scope="col">Text</th>
              <th scope="col">From</th>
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
              <tr key={entry.text}>
                <td className="data-table__mono surprise__history-text">{entry.text.slice(0, 60)}</td>
                <td>{SOURCE_NAMES[entry.source]}</td>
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
}

function SurpriseResultView({ result, stale, vocabSize, blockSize, chosen, onChoose, page, onPage, firstName, secondName }: ResultProps) {
  const { tokens, second } = result;
  const n = tokens.length;
  const comparing = second !== null;
  const top = surpriseTop(tokens, result.uniform_loss);
  const size = second ? changeSize(tokens, second) : 1;
  const shades = second ? changeShades(tokens, second, size) : surpriseShades(tokens, top);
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
    series.push({ name: secondName, points: second.flatMap((token, index) => (token.loss === null ? [] : [{ x: index + 1, y: token.loss }])) });
  }
  const references = [{ y: result.uniform_loss, label: `uniform guess, ln ${formatCount(vocabSize)} = ${formatNats(result.uniform_loss)}` }];
  if (mean !== null) references.push({ y: mean, label: `mean, ${formatNats(mean)}` });
  if (comparing && result.second_mean_loss !== null) references.push({ y: result.second_mean_loss, label: `second's mean, ${formatNats(result.second_mean_loss)}` });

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
          <dd className="num">{formatNats(result.uniform_loss)} nats</dd>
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
              <dt>Change in the mean</dt>
              <dd className="num">{result.difference_mean === null ? "–" : `${formatChange(result.difference_mean)} nats`}</dd>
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
            caption={`change in surprise, in nats: the second checkpoint's less this one's; below 0, the second found the token less surprising`}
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

      {chosen !== null && tokens[chosen] ? <Chosen index={chosen} token={tokens[chosen]} other={second?.[chosen] ?? null} /> : (
        <p className="explore-panel__note">Choose a token to see the probability the model gave it, its rank and what it expected instead.</p>
      )}

      <div className="surprise__views">
        <section className="surprise__chart">
          <h3 className="explore-panel__subtitle">Surprise at every token</h3>
          <LineChart series={series} xLabel="Token" yLabel="Surprise (nats)" references={references} height={200} formatY={formatNats} />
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

function Chosen({ index, token, other }: { index: number; token: SurpriseToken; other: SurpriseToken | null }) {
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
          At the second checkpoint: <span className="num">{formatChance(other.prob)}</span>, a surprise of <span className="num">{formatNats(other.loss)}</span> nats
          (a change of {formatChange(other.loss - token.loss)}), rank <span className="num">{formatCount(other.rank ?? 0)}</span>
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
