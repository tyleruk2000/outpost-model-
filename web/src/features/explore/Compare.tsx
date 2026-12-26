/**
 * Compare: the same prompt through two checkpoints, side by side: their tokens, the
 * chosen token's attention in every head, the logit lens with the answer traced,
 * and the likeliest next tokens.
 *
 * The first checkpoint is the one the screen has open; the second is chosen here
 * and kept in the address (`run2`, `step2`). When both read the same tokens (or one
 * reads the end of the other's, as a shorter context does), one chosen token serves
 * both sides, lined up from the end; otherwise each side keeps its own.
 */

import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { microscopeSearch } from "../microscope/index.paths";
import type { InspectResult, RunInfo, Token, TrainedOn } from "../../api/types";
import { BarList } from "../../components/BarList";
import { formatCount } from "../../components/format";
import { HeatLegend } from "../../components/Heatmap";
import { ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { exactText, TokenStrip, visibleText } from "../../components/TokenStrip";
import { shortId } from "../../api/runQueries";
import { causalMaskOf, HeadGrid, SHARE } from "./AttentionPanel";
import { ArchiveNotice, archiveOffline } from "../../components/ArchiveNotice";
import { CheckpointPicker } from "./CheckpointPicker";
import { AnswerSentence, LensTable } from "./LayersPanel";
import { formatPercent } from "./odds";
import { Panel } from "./Panel";
import { attentionRowQuery, layersQuery, oddsQuery, type PromptInputs, promptQuery } from "./queries";
import { chooseStep, type ExploreParams, savedSteps } from "./state";

/** Check the run's recorded vocabulary fingerprint before sharing token IDs. */
export function sameTokeniser(a: RunInfo, b: RunInfo): boolean {
  const fingerprint = (run: RunInfo) => (run.config.trained_on as Partial<TrainedOn> | undefined)?.tokeniser_sha256;
  const first = fingerprint(a);
  return a.id === b.id || (typeof first === "string" && /^[a-f0-9]{64}$/.test(first) && first === fingerprint(b));
}

function sameToken(a: Token, b: Token): boolean {
  return a.id === b.id && a.text === b.text;
}

/**
 * How the two sides' tokens line up, from what each checkpoint actually read: the
 * shift from a first-side index to the same token's second-side index (`index -
 * shift`), or null when they read different tokens.
 *
 * The same tokeniser is not enough: two runs with different context lengths cut a
 * long prompt to different last-N tokens, so index 3 would name different text on
 * each side. When one side's tokens are the end of the other's, the sides are lined
 * up from the end.
 */
export function alignSides(first: Token[], second: Token[]): number | null {
  const [longer, shorter] = first.length >= second.length ? [first, second] : [second, first];
  const start = longer.length - shorter.length;
  if (!shorter.every((token, index) => sameToken(token, longer[start + index] as Token))) return null;
  return first.length - second.length;
}

function checkpointName(run: RunInfo, step: number): string {
  return `${shortId(run.id)} at step ${formatCount(step)}`;
}

interface SideProps {
  side: "A" | "B";
  run: RunInfo;
  inputs: PromptInputs;
  result: InspectResult;
  position: number;
  onSelectPosition: (position: number) => void;
  updating?: boolean;
}

/** One checkpoint's views of the prompt at the chosen token. */
function Side({ side, run, inputs, result, position, onSelectPosition, updating, tokenHelp }: SideProps & { tokenHelp: string }) {
  const name = `${side} · ${checkpointName(run, inputs.step)}`;
  const rows = useQuery(attentionRowQuery(inputs, position));
  const layers = useQuery(layersQuery(inputs, position));
  const odds = useQuery(oddsQuery(inputs, position, 1, null));
  const chosen = result.tokens[position];

  const reproduce = !updating && result.arch.kind === "gpt";
  const request = snippetPrompt(inputs, result.tokens, { position });
  let attention;
  if (rows.isPending) attention = <Loading label="Reading the attention" />;
  else if (rows.isError) attention = <ErrorState error={rows.error} retry={() => void rows.refetch()} />;
  else if (rows.data.attention_row) attention = <HeadGrid pattern={rows.data.attention_row} tokens={result.tokens} position={position} causalMask={causalMaskOf(run)} opened={null} mode="fixed" />;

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
      <TokenStrip tokens={result.tokens} selected={position} onSelect={onSelectPosition} explain="explore.compare.token" sharedHelp={tokenHelp}
        label="Tokens of the prompt" qualifier={`in ${name}`} />
      <p className="explore-panel__text">Chosen: token {position}{chosen ? <>, <code>{exactText(chosen.text)}</code></> : null}</p>
      <h4 className="compare-side__heading">Attention from the chosen token</h4>
      {attention}
      {reproduce && rows.data?.attention_row ? <ReproduceThis label={`Reproduce ${side}'s attention grid in Python`} name="attention_grid" request={request} /> : null}
      <h4 className="compare-side__heading">The logit lens</h4>
      {lens}
      {reproduce && layers.data?.layers ? <ReproduceThis label={`Reproduce ${side}'s logit lens in Python`} name="logit_lens" request={request} /> : null}
      <h4 className="compare-side__heading">The likeliest next tokens</h4>
      {next}
      {reproduce && odds.data?.result.odds ? <ReproduceThis label={`Reproduce ${side}'s odds in Python`} name="odds" request={request} /> : null}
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
  // One explanation for both sides' token strips.
  const tokenHelp = useExplained("explore.compare.token");
  const second = params.run2 !== null ? runs.find((one) => one.id === params.run2) : undefined;
  const step2 = second ? chooseStep(second, params.step2) : null;
  const shared = second ? sameTokeniser(run, second) : true;
  // The same tokeniser reads the same ids; another cannot, so it is given the text.
  const inputs2: PromptInputs | null =
    second && step2 !== null ? { runId: second.id, step: step2, text: inputs.text, ...(shared && inputs.ids ? { ids: inputs.ids } : {}) } : null;
  const prompt2 = useQuery({
    ...promptQuery(inputs2 ?? { runId: "", step: 0, text: "" }),
    enabled: inputs2 !== null && !archiveOffline(second),
    placeholderData: keepPreviousData,
  });
  // Not aligned: the second side's own chosen token (in the address), the last until one is chosen.
  const own = params.pos2;
  const steps = savedSteps(run);
  const first = steps[0];
  const last = steps.at(-1);
  const canCompareEnds = first !== undefined && last !== undefined && first !== last;
  const compareEnds = () => update({ step: first ?? null, run2: run.id, step2: last ?? null, pos: null, pos2: null });

  const pickers = (
    <div className="compare-pickers">
      <div className="compare-pickers__side">
        <CheckpointPicker
          runs={runs}
          run={run}
          step={step}
          runLabel="First run"
          stepLabel="First checkpoint"
          onChange={(id, at) => update(id === run.id ? { step: at, pos: null } : { run: id, step: at, pos: null, ids: null })}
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
      {run.snapshots?.length ? <Explained action="explore.compare.first_last_saved">
        {control => <button {...control} type="button" className="button button--small" disabled={!canCompareEnds} onClick={compareEnds}>
          First saved step against the last of this run</button>}
      </Explained> : <Explained action="explore.compare.first_last">
        {control => <button {...control} type="button" className="button button--small" disabled={!canCompareEnds} onClick={compareEnds}>
          First checkpoint against the last of this run</button>}
      </Explained>}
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
  } else if (archiveOffline(second)) {
    body = <ArchiveNotice run={second} />;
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
    const T1 = result.tokens.length;
    const T2 = result2.tokens.length;
    const shift = shared ? alignSides(result.tokens, result2.tokens) : null;
    const aligned = shift !== null;
    // A position missing from the other retained window stays a gap.
    const mapped = shift !== null ? position - shift : null;
    const outside = mapped !== null && (mapped < 0 || mapped >= T2);
    const position2 = outside ? null : mapped ?? (own !== null && own < T2 ? own : T2 - 1);
    const choose2 = (next: number) => (shift !== null ? onSelectPosition(next + shift) : update({ pos2: Math.max(0, Math.min(T2 - 1, next)) }));
    body = (
      <>
        {!aligned ? (
          <p className="note">
            {shared
              ? `These two checkpoints read different tokens (${formatCount(T1)} against ${formatCount(T2)}), so the views are not aligned token for token, and each side keeps its own chosen token.`
              : `These runs have different or unverified vocabularies and read their own tokens (${formatCount(T1)} against ${formatCount(T2)}): the views are not aligned token for token, and each side keeps its own chosen token.`}
            {inputs.ids && !shared
              ? " The second side reads the text: the prompt followed by each generated token's text, joined (a token that is only part of a character shows as �), not the first side's token ids, which mean nothing to its tokeniser."
              : null}
          </p>
        ) : shift !== 0 ? (
          <p className="note">
            The two contexts differ, so the {shift > 0 ? "second" : "first"} checkpoint reads only the last {formatCount(Math.min(T1, T2))} of the {formatCount(Math.max(T1, T2))} tokens the
            other reads. The sides are lined up from the end: one chosen token, the same text on both.
            {outside ? " The chosen token is outside the second retained window. Choose a later token to compare that position." : null}
          </p>
        ) : null}
        {!prompt2.isPlaceholderData && result.arch.kind === "gpt" && result2.arch.kind === "gpt" && (
          <p className="note">
            Each Python program prints values for its own checkpoint and chosen token. Give each side its own temporary practice folder so files with the same name stay separate.
            Compare the attention weights, layer guesses or first ten raw next-token chances with the corresponding view on each side.
          </p>
        )}
        <HeatLegend domain={SHARE} curve="sqrt" format={formatPercent} caption="of the token's attention" />
        <ControlHelp {...tokenHelp.help} />
        <div className={prompt2.isPlaceholderData ? "compare compare--stale" : "compare"} aria-busy={prompt2.isPlaceholderData}>
          <Side side="A" run={run} inputs={inputs} result={result} position={position} onSelectPosition={onSelectPosition} tokenHelp={tokenHelp.help.describedId} />
          {position2 !== null
            ? <Side side="B" run={second} inputs={inputs2} result={result2} position={position2} onSelectPosition={choose2} updating={prompt2.isPlaceholderData} tokenHelp={tokenHelp.help.describedId} />
            : <Empty title="This occurrence is outside model B’s input" hint="Choose a token in the shared part of the two retained windows." />}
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
      {second && step2 !== null && (second.id !== run.id
        ? <p><Link to={`/runs/compare?ids=${run.id},${second.id}`}>Compare verified saved models</Link></p>
        : step2 !== step && <p><Link to={`/microscope?${microscopeSearch({ runId: run.id, step, compare: step2, view: "prompt" })}`}>
          Compare this run’s verified saved steps</Link></p>)}
      {second?.archived && !archiveOffline(second) && <ArchiveNotice run={second} />}
      {body}
    </Panel>
  );
}
