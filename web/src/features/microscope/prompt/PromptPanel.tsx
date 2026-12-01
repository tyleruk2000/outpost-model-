import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import { ApiError } from "../../../api/client";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { useAccessRequired } from "../../access/session";
import { guideHref } from "../../guides/guideSlugs";
import { useMicroscopeSelection, type MicroscopeSelectionPair } from "../selection";
import { PromptGenerate } from "./PromptGenerate";
import { PromptReadout } from "./PromptReadout";
import { isStalePromptSource, observePrompt, type GeneratePrompt, type ObservePrompt, type PromptBuild, type PromptObservation, type PromptRequest, type PromptView } from "./promptApi";
import "./prompt.css";

type Kind = PromptView["kind"];
type Result = { kind: "idle" | "working" } | { kind: "failed"; error: unknown } | { kind: "ready"; value: PromptObservation };
interface Props {
  architecture?: PromptBuild;
  initialView?: Kind;
  read?: ObservePrompt;
  generate?: GeneratePrompt;
  onPrivateRefusal?: (value: true) => void;
  onReopen?: (step: number) => void;
}
const lifetime = 15 * 60 * 1000;

function Session({ pair, architecture, initialView = "prediction", read = observePrompt, generate, onPrivateRefusal, onReopen }: Props & { pair: MicroscopeSelectionPair }) {
  const [text, setText] = useState("");
  const [kind, setKind] = useState<Kind>(initialView);
  const [position, setPosition] = useState("");
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [feature, setFeature] = useState(0);
  const [suffix, setSuffix] = useState(false);
  const [state, setState] = useState<Result>({ kind: "idle" });
  const active = useRef<AbortController | null>(null);
  const expiry = useRef<number | undefined>(undefined);
  const contextLimit = Math.min(128, architecture?.block_size ?? 128);
  const hasMlp = architecture?.use_mlp ?? true;
  const comparison = pair.comparison;

  useEffect(() => () => {
    active.current?.abort();
    window.clearTimeout(expiry.current);
  }, []);

  function clear() {
    active.current?.abort();
    active.current = null;
    setState({ kind: "idle" });
  }

  function fail(error: unknown) {
    if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal?.(true);
    setState({ kind: "failed", error });
  }

  function renewExpiry() {
    window.clearTimeout(expiry.current);
    expiry.current = window.setTimeout(() => {
      clear();
      setText("");
    }, lifetime);
  }

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    clear();
    renewExpiry();
    const controller = new AbortController();
    active.current = controller;
    const view: PromptView = kind === "attention" ? { kind, layer, head }
      : kind === "activations" ? { kind, layer, ...(hasMlp && { feature_start: feature }) } : { kind };
    const body: PromptRequest = {
      input: { kind: "text", text }, position: position === "" ? null : Number(position),
      window_policy: suffix ? "take_suffix" : "require_fit", view,
    };
    setState({ kind: "working" });
    try {
      const value = await read(pair, body, controller.signal);
      if (!controller.signal.aborted) setState({ kind: "ready", value });
    } catch (error) {
      if (!controller.signal.aborted) fail(error);
    } finally {
      if (active.current === controller) active.current = null;
    }
  }

  return <>
    <form className="prompt-form" onSubmit={event => void run(event)}>
      <label className="field">
        <span className="field__label">Text for the model</span>
        <textarea className="field__input" required maxLength={4096} rows={3} value={text}
          onChange={event => { clear(); setText(event.target.value); renewExpiry(); }} />
      </label>
      <div className="prompt-fields">
        <label className="field">
          <span className="field__label">What to inspect</span>
          <select className="field__input" value={kind} onChange={event => { clear(); setKind(event.target.value as Kind); }}>
            <option value="prediction">Next-token prediction</option>
            <option value="attention">Attention</option>
            <option value="activations">Activations</option>
          </select>
        </label>
        <label className="field">
          <span className="field__label">Token position</span>
          <input className="field__input" type="number" min={0} max={contextLimit - 1} placeholder="Last token"
            value={position} onChange={event => { clear(); setPosition(event.target.value); }} />
        </label>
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
      <label className="prompt-option">
        <input type="checkbox" checked={suffix} onChange={event => { clear(); setSuffix(event.target.checked); }} />
        If the input is longer, take the last {contextLimit} tokens
      </label>
      <div className="prompt-actions">
        <button className="button button--primary" type="submit" disabled={state.kind === "working"}>Follow the input</button>
        {state.kind === "working" && <button className="button" type="button" onClick={clear}>Stop reading</button>}
      </div>
    </form>
    {state.kind === "working" && <Loading label="Reading the input with the saved model" />}
    {state.kind === "failed" && <>
      <ErrorState error={state.error} />
      {onReopen && isStalePromptSource(state.error) &&
        <div className="prompt-actions">
          <button className="button button--small" type="button" onClick={() => onReopen(pair.primary.step)}>Reopen step {pair.primary.step}</button>
          {comparison && <button className="button button--small" type="button" onClick={() => onReopen(comparison.step)}>Reopen step {comparison.step}</button>}
        </div>}
    </>}
    {state.kind === "ready" && <>
      <PromptReadout observation={state.value} />
      {state.value.primary.evidence.kind === "prediction" && !pair.comparison &&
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
    <p>What happened when this saved model read my text?</p>
    <p>The tokeniser splits the input into pieces. Each piece has a vocabulary ID, and each occurrence has a position starting at 0.</p>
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
