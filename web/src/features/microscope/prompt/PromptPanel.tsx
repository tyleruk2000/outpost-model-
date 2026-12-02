import { useEffect, useId, useRef, useState, type FormEvent, type RefObject } from "react";
import { Link } from "react-router";
import { ApiError } from "../../../api/client";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { useAccessRequired } from "../../access/session";
import { guideHref } from "../../guides/guideSlugs";
import { canReadSavedEvidence, useMicroscopeSelection, type MicroscopeSelectionPair } from "../selection";
import { usePlaybackReadiness } from "../timeline/readiness";
import { PromptGenerate } from "./PromptGenerate";
import { PromptReadout } from "./PromptReadout";
import { isStalePromptSource, observePrompt, type GeneratePrompt, type ObservePrompt, type PromptBuild, type PromptInput,
  type PromptObservation, type PromptRequest, type PromptView } from "./promptApi";
import "./prompt.css";

type Kind = Exclude<PromptView["kind"], "operation">;
type Result = { kind: "idle" | "working" } | { kind: "failed"; error: unknown } | { kind: "ready"; value: PromptObservation };
type Retained = Extract<PromptInput, { kind: "ids" }>;
export interface PromptPlaybackDraft {
  text: string; kind: Kind; position: string; layer: number; head: number; feature: number; suffix: boolean;
  activationFeatures: boolean;
  retained?: Retained;
  observation?: { source: string; value: PromptObservation; selected?: { query: number; key: number } };
  expires: number;
}
interface Props {
  architecture?: PromptBuild;
  initialView?: Kind;
  read?: ObservePrompt;
  generate?: GeneratePrompt;
  onPrivateRefusal?: (value: true) => void;
  onReopen?: (step: number) => void;
  playbackDraft?: RefObject<PromptPlaybackDraft | undefined>;
  onPlaybackDraftChange?: (draft: PromptPlaybackDraft | undefined) => void;
  onPlaybackDraftExpiry?: (deadline: number) => void;
  playback?: PromptPlaybackDraft;
  onStopPlayback?: () => void;
  recorded?: Retained;
}
const lifetime = 15 * 60 * 1000;

function expiredPlayback() {
  return new ApiError({ status: 409, code: "prompt_playback_expired", message: "The retained prompt has expired.",
    hint: "Follow an input again to use it in playback." });
}

function Session({ pair, architecture, initialView = "prediction", read = observePrompt, generate, onPrivateRefusal,
  onReopen, playbackDraft, onPlaybackDraftChange, onPlaybackDraftExpiry, playback, onStopPlayback, recorded }: Props & { pair: MicroscopeSelectionPair }) {
  const candidate = playback ?? playbackDraft?.current;
  const remembered = candidate && candidate.expires > Date.now() ? candidate : undefined;
  const [text, setText] = useState(remembered?.text ?? "");
  const [kind, setKind] = useState<Kind>(remembered?.kind ?? initialView);
  const [position, setPosition] = useState(remembered?.position ?? "");
  const [layer, setLayer] = useState(remembered?.layer ?? 0);
  const [head, setHead] = useState(remembered?.head ?? 0);
  const [feature, setFeature] = useState(remembered?.feature ?? 0);
  const [suffix, setSuffix] = useState(remembered?.suffix ?? false);
  const [retained, setRetained] = useState(remembered?.retained);
  const [expires, setExpires] = useState(remembered?.expires);
  const source = JSON.stringify([pair.primary, pair.comparison]);
  const previous = !playback && remembered?.observation?.source === source ? remembered.observation : undefined;
  const [state, setState] = useState<Result>(previous ? { kind: "ready", value: previous.value } : { kind: "idle" });
  const [selected, setSelected] = useState(previous?.selected);
  const active = useRef<AbortController | null>(null);
  const auto = useRef<AbortController | null>(null);
  const contextLimit = Math.min(128, architecture?.block_size ?? 128);
  const hasMlp = architecture?.use_mlp ?? true;
  const comparison = pair.comparison;
  usePlaybackReadiness(state.kind === "failed" ? "failed" : state.kind === "working" || (playback && state.kind === "idle")
    ? "pending" : "ready");

  useEffect(() => () => active.current?.abort(), []);
  useEffect(() => {
    if (!expires || onPlaybackDraftChange) return;
    const timer = window.setTimeout(() => eraseExpired(expires), Math.max(0, expires - Date.now()));
    return () => window.clearTimeout(timer);
  }, [expires, onPlaybackDraftChange, playback]);
  useEffect(() => {
    if (!playbackDraft) return;
    const draft = expires ? { text, kind, position, layer, head, feature, suffix, retained, expires, activationFeatures: hasMlp,
      observation: state.kind === "ready" ? { source, value: state.value, selected } : undefined } : undefined;
    if (onPlaybackDraftChange) onPlaybackDraftChange(draft);
    else playbackDraft.current = draft;
  }, [playbackDraft, onPlaybackDraftChange, expires, text, kind, position, layer, head, feature, suffix, retained, hasMlp, source, selected, state]);

  useEffect(() => {
    if (!playback) {
      if (auto.current) {
        auto.current = null;
        setState(current => current.kind === "working" ? { kind: "idle" } : current);
      }
      return;
    }
    let cancelled = false;
    void Promise.resolve().then(() => { if (!cancelled) void follow(playback); });
    return () => {
      cancelled = true;
      auto.current?.abort();
    };
  }, [playback]);

  function clear() {
    active.current?.abort();
    active.current = null;
    setState({ kind: "idle" });
  }

  function eraseExpired(deadline: number) {
    clear();
    auto.current = null;
    setText("");
    setRetained(undefined);
    setExpires(undefined);
    onPlaybackDraftExpiry?.(deadline);
    if (playback) setState({ kind: "failed", error: expiredPlayback() });
  }

  function fail(error: unknown) {
    if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal?.(true);
    setState({ kind: "failed", error });
  }

  async function follow(probe?: PromptPlaybackDraft, at?: number) {
    if (!canReadSavedEvidence(pair.authorise)) return;
    const now = Date.now();
    const oldDeadline = probe?.expires ?? expires;
    if (oldDeadline !== undefined && oldDeadline <= now) {
      eraseExpired(oldDeadline);
      return;
    }
    clear();
    if (probe && !probe.retained) {
      setState({ kind: "failed", error: expiredPlayback() });
      return;
    }
    const deadline = oldDeadline ?? now + lifetime;
    if (!probe && !recorded) setExpires(deadline);
    const controller = new AbortController();
    active.current = controller;
    if (probe) auto.current = controller;
    const requestedKind = probe?.kind ?? kind;
    const requestedLayer = probe?.layer ?? layer;
    const view: PromptView = requestedKind === "attention" ? { kind: requestedKind, layer: requestedLayer, head: probe?.head ?? head }
      : requestedKind === "activations" ? { kind: requestedKind, layer: requestedLayer,
        ...((probe?.activationFeatures ?? hasMlp) && { feature_start: probe?.feature ?? feature }) } : { kind: requestedKind };
    const selectedPosition = recorded ? "" : at === undefined ? probe?.position ?? position : String(at);
    const input = recorded ?? probe?.retained ?? retained;
    const body: PromptRequest = {
      input: input ?? { kind: "text", text }, position: selectedPosition === "" ? null : Number(selectedPosition),
      window_policy: suffix && !input ? "take_suffix" : "require_fit", view,
    };
    function acceptsCompletion() {
      if (!canReadSavedEvidence(pair.authorise, controller.signal)) return false;
      if (recorded || Date.now() < deadline) return true;
      eraseExpired(deadline);
      return false;
    }
    setState({ kind: "working" });
    try {
      const value = await read(pair, body, controller.signal);
      if (acceptsCompletion()) {
        if (!recorded) setRetained({ kind: "ids", ids: value.input.ids, tokeniser_sha256: value.primary.source.tokeniser.sha256,
          supplied_window: { first: value.input.first, total: value.input.total } });
        setSelected(value.primary.evidence.kind === "attention" ? {
          query: value.input.position, key: selected && selected.key < value.input.ids.length ? selected.key : value.input.position,
        } : undefined);
        setState({ kind: "ready", value });
      }
    } catch (error) {
      if (acceptsCompletion()) fail(error);
    } finally {
      if (active.current === controller) active.current = null;
      if (auto.current === controller && !controller.signal.aborted) auto.current = null;
    }
  }

  return <>
    <form className="prompt-form" onSubmit={(event: FormEvent<HTMLFormElement>) => { event.preventDefault(); void follow(); }}>
      {!recorded && <label className="field">
        <span className="field__label">Text for the model</span>
        <textarea className="field__input" required maxLength={4096} rows={3} value={text}
          onChange={event => {
            clear();
            setSelected(undefined);
            setText(event.target.value);
            setRetained(undefined);
            setExpires(Date.now() + lifetime);
          }} />
      </label>}
      <div className="prompt-fields">
        <label className="field">
          <span className="field__label">What to inspect</span>
          <select className="field__input" value={kind} onChange={event => { clear(); setKind(event.target.value as Kind); }}>
            <option value="prediction">Next-token prediction</option>
            <option value="attention">Attention</option>
            <option value="activations">Activations</option>
          </select>
        </label>
        {!recorded && <label className="field">
          <span className="field__label">Token position</span>
          <input className="field__input" type="number" min={0} max={contextLimit - 1} placeholder="Last token"
            value={position} onChange={event => { clear(); setPosition(event.target.value); }} />
        </label>}
        {kind !== "prediction" && <label className="field">
          <span className="field__label">Layer index</span>
          <input className="field__input" type="number" min={0} max={(architecture?.n_layer ?? 6) - 1}
            required value={layer} onChange={event => { clear(); setLayer(event.target.valueAsNumber); }} />
        </label>}
        {kind === "attention" && <label className="field">
          <span className="field__label">Head index</span>
          <input className="field__input" type="number" min={0} max={(architecture?.n_head ?? 8) - 1}
            required value={head} onChange={event => { clear(); setHead(event.target.valueAsNumber); }} />
        </label>}
        {kind === "activations" && hasMlp && <label className="field">
          <span className="field__label">First MLP feature</span>
          <input className="field__input" type="number" min={0} max={(architecture?.n_embd ?? 192) * 4 - 1}
            required value={feature} onChange={event => { clear(); setFeature(event.target.valueAsNumber); }} />
        </label>}
      </div>
      {!recorded && <label className="prompt-option">
        <input type="checkbox" checked={suffix} onChange={event => {
          clear(); setRetained(undefined); setSuffix(event.target.checked);
        }} />
        If the input is longer, take the last {contextLimit} tokens
      </label>}
      <div className="prompt-actions">
        <button className="button button--primary" type="submit" disabled={state.kind === "working"}>
          {recorded ? "Calculate recorded input" : "Follow the input"}
        </button>
        {state.kind === "working" && <button className="button" type="button" onClick={() => {
          if (playback) onStopPlayback?.();
          clear();
        }}>Stop reading</button>}
      </div>
    </form>
    {retained && state.kind !== "working" && <p>Follow the input or play the saved steps to read these same retained token IDs.</p>}
    {state.kind === "working" && <Loading label="Reading the input with the saved model" />}
    {state.kind === "failed" && <>
      <ErrorState error={state.error} />
      {onReopen && (!recorded || comparison) && isStalePromptSource(state.error) &&
        <div className="prompt-actions">
          {!recorded && <button className="button button--small" type="button" onClick={() => onReopen(pair.primary.step)}>Reopen step {pair.primary.step}</button>}
          {comparison && <button className="button button--small" type="button" onClick={() => onReopen(comparison.step)}>Reopen step {comparison.step}</button>}
        </div>}
    </>}
    {state.kind === "ready" && <>
      <PromptReadout observation={state.value} selected={selected} onSelection={(query, key) => {
        if (!recorded) setPosition(String(query));
        setSelected({ query, key });
      }} recalculate={recorded ? undefined : query => void follow(undefined, query)} />
      {!recorded && state.value.primary.evidence.kind === "prediction" && !pair.comparison &&
        <PromptGenerate source={pair.primary} observation={state.value} generate={generate} onSourceFailure={fail} />}
    </>}
  </>;
}

export function PromptPanel(props: Props) {
  const pair = useMicroscopeSelection();
  const accessRequired = useAccessRequired();
  const title = useId();
  return <section className="prompt-panel" aria-labelledby={title}>
    <h2 id={title}>Follow an actual prediction</h2>
    {props.recorded
      ? <p>Calculate the last retained position using the exact IDs that led to the recorded choice.</p>
      : <><p>What happened when this saved model read my text?</p>
        <p>The tokeniser splits the input into pieces. Each piece has a vocabulary ID, and each occurrence has a position starting at 0.</p></>}
    <details>
      <summary>How the model reads the pieces</summary>
      <p>Each ID selects a learned lookup row. Attention mixes information across positions. The blocks update each piece's
        activation, the temporary numbers for this input. The output projection then gives a score to every vocabulary ID.</p>
      <p>Training changes the saved weights used in these operations. A comparison uses the same input IDs in both saved models,
        so differences show how the two steps read this particular input.</p>
      <p><Link to={guideHref("docs/follow-a-prediction.md")}>Follow a prediction in the guide</Link></p>
    </details>
    {pair && !accessRequired
      ? <Session key={JSON.stringify([pair, props.initialView])} pair={pair} {...props} />
      : <Empty title="Choose a verified saved step" hint="Open a saved GPT model and confirm access if the run is private." />}
  </section>;
}
