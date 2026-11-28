/**
 * Compare: the same prompt through two checkpoints, side by side: their tokens, the
 * chosen token's attention in every head, the logit lens with the answer traced,
 * and the likeliest next tokens.
 *
 * The first checkpoint is the one the screen has open; the second is chosen here
 * and kept in the address (`run2`, `step2`). Two checkpoints with the same tokeniser
 * cut the prompt the same way, so one chosen token serves both sides; with
 * different tokenisers the sides are not aligned and each keeps its own.
 */

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import type { InspectResult, RunInfo } from "../../api/types";
import { BarList } from "../../components/BarList";
import { formatCount } from "../../components/format";
import { HeatLegend } from "../../components/Heatmap";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { exactText, TokenStrip, visibleText } from "../../components/TokenStrip";
import { shortId } from "../runs/queries";
import { HeadGrid, SHARE } from "./AttentionPanel";
import { CheckpointPicker } from "./CheckpointPicker";
import { AnswerSentence, LensTable } from "./LayersPanel";
import { formatPercent } from "./odds";
import { Panel } from "./Panel";
import { attentionRowQuery, layersQuery, oddsQuery, type PromptInputs, promptQuery } from "./queries";
import { chooseStep, type ExploreParams } from "./state";

function tokeniserOf(run: RunInfo): string | null {
  return typeof run.config.tokeniser_id === "string" ? run.config.tokeniser_id : null;
}

/** Whether two runs cut text the same way: the same tokeniser. */
export function sameTokeniser(a: RunInfo, b: RunInfo): boolean {
  const first = tokeniserOf(a);
  return first !== null && first === tokeniserOf(b);
}

function checkpointName(run: RunInfo, step: number): string {
  return `${shortId(run.id)} at step ${formatCount(step)}`;
}

interface SideProps {
  name: string;
  inputs: PromptInputs;
  result: InspectResult;
  position: number;
  onSelectPosition: (position: number) => void;
}

/** One checkpoint's views of the prompt at the chosen token. */
function Side({ name, inputs, result, position, onSelectPosition }: SideProps) {
  const rows = useQuery(attentionRowQuery(inputs, position));
  const layers = useQuery(layersQuery(inputs, position));
  const odds = useQuery(oddsQuery(inputs, position, 1, null));
  const chosen = result.tokens[position];

  let attention;
  if (rows.isPending) attention = <Loading label="Reading the attention" />;
  else if (rows.isError) attention = <ErrorState error={rows.error} retry={() => void rows.refetch()} />;
  else if (rows.data.attention_row) attention = <HeadGrid pattern={rows.data.attention_row} tokens={result.tokens} position={position} opened={null} mode="fixed" />;

  let lens;
  if (layers.isPending) lens = <Loading label="Following the residual stream" />;
  else if (layers.isError) lens = <ErrorState error={layers.error} retry={() => void layers.refetch()} />;
  else if (layers.data.layers) {
    lens = (
      <>
        <p className="explore-panel__text">
          <AnswerSentence chosen={chosen} answer={layers.data.layers.answer} />
        </p>
        <LensTable lens={layers.data.layers.lens} answer={layers.data.layers.answer} vocabSize={result.arch.vocab_size} />
      </>
    );
  }

  let next;
  if (odds.isPending) next = <Loading label="Working out the odds" />;
  else if (odds.isError) next = <ErrorState error={odds.error} retry={() => void odds.refetch()} />;
  else if (odds.data.result.odds) {
    const raw = odds.data.result.odds.raw.slice(0, 10);
    next = (
      <BarList
        items={raw.map((candidate) => ({ key: candidate.id, label: visibleText(candidate.text) || "∅", value: candidate.prob }))}
        label={`${name}: the likeliest next tokens`}
        max={raw[0]?.prob ?? 1}
        format={formatPercent}
      />
    );
  }

  return (
    <section className="compare-side" aria-label={name}>
      <h3 className="explore-panel__subtitle">{name}</h3>
      <p className="explore-panel__note">
        {result.arch.n_layer} {result.arch.n_layer === 1 ? "layer" : "layers"} · {result.arch.n_head} heads · width {result.arch.n_embd} · {formatCount(result.tokens.length)}{" "}
        tokens
      </p>
      <TokenStrip tokens={result.tokens} selected={position} onSelect={onSelectPosition} label={`${name}: tokens of the prompt`} />
      <p className="explore-panel__text">Chosen: token {position + 1}{chosen ? <>, <code>{exactText(chosen.text)}</code></> : null}</p>
      <h4 className="compare-side__heading">Attention from the chosen token</h4>
      {attention}
      <h4 className="compare-side__heading">The logit lens</h4>
      {lens}
      <h4 className="compare-side__heading">The likeliest next tokens</h4>
      {next}
    </section>
  );
}

export interface CompareProps {
  run: RunInfo;
  step: number;
  runs: RunInfo[];
  params: ExploreParams;
  /** The prompt (or the moment of Step through) the panels show, on the first checkpoint. */
  inputs: PromptInputs;
  result: InspectResult;
  position: number;
  onSelectPosition: (position: number) => void;
  update: (changes: Partial<ExploreParams>) => void;
}

export function Compare({ run, step, runs, params, inputs, result, position, onSelectPosition, update }: CompareProps) {
  const second = params.run2 !== null ? runs.find((one) => one.id === params.run2) : undefined;
  const step2 = second ? chooseStep(second, params.step2) : null;
  const aligned = second ? sameTokeniser(run, second) : true;
  // The same tokeniser reads the same ids; another cannot, so it is given the text.
  const inputs2: PromptInputs | null =
    second && step2 !== null ? { runId: second.id, step: step2, text: inputs.text, ...(aligned && inputs.ids ? { ids: inputs.ids } : {}) } : null;
  const prompt2 = useQuery({
    ...promptQuery(inputs2 ?? { runId: "", step: 0, text: "" }),
    enabled: inputs2 !== null,
    placeholderData: keepPreviousData,
  });
  // Not aligned: the second side's own chosen token (in the address), the last until one is chosen.
  const own = params.pos2;
  const first = run.checkpoints[0];
  const last = run.checkpoints[run.checkpoints.length - 1];

  const pickers = (
    <div className="compare-pickers">
      <div className="compare-pickers__side">
        <CheckpointPicker
          runs={runs}
          run={run}
          step={step}
          runLabel="First run"
          stepLabel="First checkpoint"
          onChange={(id, at) => update({ run: id, step: at, pos: null })}
        />
      </div>
      <div className="compare-pickers__side">
        <CheckpointPicker
          runs={runs}
          run={second}
          step={step2}
          runLabel="Second run"
          stepLabel="Second checkpoint"
          placeholder="Choose a checkpoint to compare"
          onChange={(id, at) => update({ run2: id === "" ? null : id, step2: at, pos2: null })}
        />
      </div>
      <button
        type="button"
        className="button button--small"
        disabled={first === undefined || last === undefined || first === last}
        onClick={() => update({ step: first ?? null, run2: run.id, step2: last ?? null, pos: null, pos2: null })}
      >
        First checkpoint against the last of this run
      </button>
    </div>
  );

  let body;
  if (params.run2 === null) {
    body = (
      <Empty
        title="Choose a second checkpoint"
        hint="Any checkpoint of any run: an early one of this run to see what training changed, or another run to see what its settings did."
      />
    );
  } else if (!second) {
    body = <Empty title="No such run" hint={`There is no run ${params.run2}; it may have been deleted. Choose another.`} />;
  } else if (!inputs2) {
    body = (
      <Empty
        title="No checkpoint yet"
        hint={`Run ${shortId(second.id)} has not saved a checkpoint yet. One is saved every so often while it trains, and when it stops or ends.`}
      />
    );
  } else if (prompt2.isPending) body = <Loading label="Running the prompt through the second checkpoint" />;
  else if (prompt2.isError) body = <ErrorState error={prompt2.error} retry={() => void prompt2.refetch()} />;
  else {
    const result2 = prompt2.data;
    const T2 = result2.tokens.length;
    const position2 = aligned ? Math.min(position, T2 - 1) : own !== null && own < T2 ? own : T2 - 1;
    const choose2 = (next: number) => (aligned ? onSelectPosition(next) : update({ pos2: Math.max(0, Math.min(T2 - 1, next)) }));
    body = (
      <>
        {!aligned ? (
          <p className="note">
            These two runs use different tokenisers, so they cut the prompt into different tokens ({formatCount(result.tokens.length)} against {formatCount(T2)}): the views are not
            aligned token for token, and each side keeps its own chosen token.
            {inputs.ids ? " The second side reads the generated text decoded, not the first side's token ids, which mean nothing to its tokeniser." : null}
          </p>
        ) : null}
        <HeatLegend domain={SHARE} curve="sqrt" format={formatPercent} caption="of the token's attention" />
        <div className={prompt2.isPlaceholderData ? "compare compare--stale" : "compare"} aria-busy={prompt2.isPlaceholderData}>
          <Side name={checkpointName(run, step)} inputs={inputs} result={result} position={position} onSelectPosition={onSelectPosition} />
          <Side name={checkpointName(second, inputs2.step)} inputs={inputs2} result={result2} position={position2} onSelectPosition={choose2} />
        </div>
      </>
    );
  }

  return (
    <Panel
      section="compare"
      title="Compare"
      lede="The same prompt on two checkpoints side by side: an early and a late one of a run, or two different runs."
      topics={["compare"]}
    >
      {pickers}
      {body}
    </Panel>
  );
}
