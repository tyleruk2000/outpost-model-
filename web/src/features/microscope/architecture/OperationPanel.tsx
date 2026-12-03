import { useEffect, useId, useRef, useState, type FormEvent, type RefObject } from "react";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../../api/client";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { useAccessRequired } from "../../access/session";
import { readChatHandoffKey } from "../../chat/chatHandoff";
import { microscopeSearch } from "../paths";
import { readRecordedPrompt } from "../prompt/recordedPrompt";
import { isStalePromptSource, observePrompt, type Operation, type OperationView, type PromptBuild, type PromptInput,
  type PromptObservation, type SavedWeightCell } from "../prompt/promptApi";
import type { PromptPlaybackDraft } from "../prompt/PromptPanel";
import { canReadSavedEvidence, type MicroscopeSelectionPair } from "../selection";
import { OperationReadout } from "./OperationReadout";
import { operationChoices, operationDescriptions, selectionLimits } from "./operations";

type Retained = Extract<PromptInput, { kind: "ids" }>;
export type RecordedOperation = { input: Retained | null; expires: number };
export type OperationDraft = {
  node: string; operation: Operation; text: string; position: string; coordinate: string;
  head: number; key: string; part: NonNullable<OperationView["part"]>; start: number; suffix: boolean;
  expires?: number; retained?: Retained; receipt?: PromptObservation; dirty?: boolean;
};

interface Props {
  node: string;
  build: PromptBuild;
  pair: MicroscopeSelectionPair;
  draft?: RefObject<OperationDraft | undefined>;
  prompt?: PromptPlaybackDraft;
  recorded?: RecordedOperation;
  onDeadline?: (deadline: number) => void;
  onRetain?: (receipt: PromptObservation, expires: number, text: string) => void;
  onOpenWeight?: (cell: SavedWeightCell, expires: number) => void;
  onReopen?: (step: number) => void;
  onPrivateRefusal?: (refused: true) => void;
}

const duration = 15 * 60_000;
const numeric = /^\d+$/;

function initial(node: string, preferred: Operation, head: number, prompt?: PromptPlaybackDraft,
  previous?: OperationDraft, recorded?: RecordedOperation): OperationDraft {
  const prior = previous?.expires && previous.expires > Date.now() ? previous : undefined;
  const retained = recorded ? recorded.input ?? undefined : prompt?.retained ?? prior?.retained;
  const exact = prior?.node === node && (prior.dirty || !retained || prior.retained === retained ||
    (prior.retained?.ids === retained.ids && prior.position === prompt?.position));
  if (exact) return prior;
  return { node, operation: preferred, head, text: prompt?.text ?? prior?.text ?? "",
    position: prompt?.position ?? prior?.position ?? "", coordinate: "0", part: "query", start: 0,
    key: String(prompt?.observation?.selected?.key ?? 0), suffix: prompt?.suffix ?? prior?.suffix ?? false,
    expires: recorded?.expires ?? prompt?.expires ?? prior?.expires, retained };
}

function NumberField({ label, max, value, update, optional }: {
  label: string; max: number; value: string; update: (next: string) => void; optional?: boolean;
}) {
  return <label className="field">
    <span className="field__label">{label}</span>
    <input className="field__input" type="number" min={0} max={max} required={!optional} value={value}
      onChange={event => update(event.target.value)} />
  </label>;
}

export function OperationPanel({ node, build, pair, draft, prompt, recorded, onDeadline, onRetain, onOpenWeight, onReopen, onPrivateRefusal }: Props) {
  const { operations, layer, pinnedHead } = operationChoices(node);
  const preferred = operations[0]!;
  const id = useId();
  const [address] = useSearchParams();
  const reply = readChatHandoffKey(address);
  const [state, setState] = useState(() => initial(node, preferred, pinnedHead ?? prompt?.head ?? 0, prompt, draft?.current, recorded));
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<unknown>();
  const [expired, setExpired] = useState(false);
  const active = useRef<AbortController | null>(null);
  const accessNeeded = useAccessRequired();
  const description = operationDescriptions[state.operation];
  const { withHead, keyOnly, coordinateCount, paged } = selectionLimits(state.operation, build);
  const needsKey = keyOnly || (state.operation === "qkv_projection" && state.part !== "query");
  const limit = Math.min(128, build.block_size);
  const retained = recorded ? recorded.input ?? undefined : state.retained;
  const keyLimit = (retained?.ids.length ?? limit) - 1;
  const valid = (!needsKey || numeric.test(state.key)) && (!coordinateCount || numeric.test(state.coordinate)) &&
    (state.position === "" || numeric.test(state.position));
  const view = microscopeSearch({ runId: pair.primary.runId, step: pair.primary.step, format: pair.primary.format,
    compare: pair.comparison?.step, view: "prompt", reply, panel: "predictions" });

  function store(next: OperationDraft) {
    if (draft && canReadSavedEvidence(pair.authorise)) {
      draft.current = next;
      if (next.expires !== undefined) onDeadline?.(next.expires);
    }
    setState(next);
  }

  function cancel() {
    active.current?.abort();
    active.current = null;
    setPending(false);
  }

  function edit(next: Partial<OperationDraft>) {
    cancel();
    setError(undefined);
    store({ ...state, ...next, expires: state.expires ?? Date.now() + duration, receipt: undefined, dirty: true });
  }

  useEffect(() => () => active.current?.abort(), []);
  useEffect(() => {
    function clear() {
      if (!accessNeeded && (!state.expires || state.expires > Date.now())) return;
      active.current?.abort();
      active.current = null;
      if (draft) draft.current = undefined;
      setPending(false);
      setError(undefined);
      setExpired(true);
      setState(initial(node, preferred, pinnedHead ?? 0));
    }
    if (accessNeeded) {
      clear();
      return;
    }
    if (!state.expires) return;
    const timer = window.setTimeout(clear, Math.max(0, state.expires - Date.now()));
    window.addEventListener("focus", clear);
    return () => { window.clearTimeout(timer); window.removeEventListener("focus", clear); };
  }, [accessNeeded, state.expires, draft, node, pinnedHead, preferred]);

  async function run(start: number) {
    const deadline = recorded?.expires ?? state.expires ?? Date.now() + duration;
    if (accessNeeded || !valid || (!retained && !state.text.trim()) || !canReadSavedEvidence(pair.authorise) || Date.now() >= deadline) return;
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setPending(true);
    setError(undefined);
    const wanted: OperationView = {
      kind: "operation", operation: state.operation,
      ...(layer !== undefined && { layer }), ...(withHead && { head: pinnedHead ?? state.head }),
      ...(coordinateCount > 0 && { coordinate: Number(state.coordinate) }),
      ...(needsKey && { key: Number(state.key) }), ...(state.operation === "qkv_projection" && { part: state.part }),
      ...(paged && { start }),
    };
    const body = { input: retained ?? { kind: "text" as const, text: state.text },
      position: recorded || state.position === "" ? null : Number(state.position),
      window_policy: !retained && state.suffix ? "take_suffix" as const : "require_fit" as const, view: wanted };
    function accepts() {
      return active.current === controller && Date.now() < deadline && canReadSavedEvidence(pair.authorise, controller.signal);
    }
    try {
      const read = recorded ? readRecordedPrompt : observePrompt;
      const receipt = await read(pair, body, controller.signal);
      if (accepts()) {
        const { input, primary } = receipt;
        const nextRetained = { kind: "ids" as const, ids: input.ids, tokeniser_sha256: primary.source.tokeniser.sha256,
          supplied_window: { first: input.first, total: input.total } };
        store({ ...state, position: String(input.position), retained: nextRetained, receipt, expires: deadline, start, dirty: false });
        if (!recorded) onRetain?.(receipt, deadline, state.text);
      }
    } catch (caught) {
      if (accepts()) {
        setError(caught);
        if (caught instanceof ApiError && caught.code === "private_training_data") onPrivateRefusal?.(true);
      }
    } finally {
      if (active.current === controller) {
        active.current = null;
        setPending(false);
      }
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void run(0);
  }

  if (recorded && (!recorded.input || expired)) return <Empty title="Exact recorded input unavailable"
    hint="This operation needs the original retained token IDs and saved revision. The recorded choice stays above." />;
  const row = state.receipt?.primary.evidence;
  const head = pinnedHead ?? state.head;
  return <section className="architecture-operation" aria-labelledby={id}>
    <div>
      <h4 id={id}>Follow one calculation</h4>
      <p>Pick a token occurrence and inspect one value this saved model passes to the next operation.</p>
    </div>
    <form className="architecture-operation__form" onSubmit={submit}>
      {recorded ? <p>This reads the last retained token that led to the recorded reply. The original sampled choice stays above.</p>
        : retained ? <p>Using the same {retained.ids.length} retained token IDs. <button className="button button--small" type="button"
          onClick={() => { setExpired(false); edit({ retained: undefined, position: "", key: "0" }); }}>Use different input</button></p>
        : <label className="field"><span className="field__label">Input text</span>
          <textarea className="field__input" required rows={2} maxLength={4096} value={state.text}
            onChange={event => { setExpired(false); edit({ text: event.target.value }); }} />
        </label>}
      {!recorded && !retained && <label className="prompt-option">
        <input type="checkbox" checked={state.suffix} onChange={event => edit({ suffix: event.target.checked })} />
        If the input is longer, take the last {limit} tokens
      </label>}
      {expired && !recorded && <p role="status">The previous input and calculation have expired. Enter an input again.</p>}
      <div className="architecture-operation__fields">
        {operations.length > 1 && <label className="field"><span className="field__label">Operation</span>
          <select className="field__input" value={state.operation}
            onChange={event => edit({ operation: event.target.value as Operation, coordinate: "0", start: 0 })}>
            {operations.map(operation => <option value={operation} key={operation}>{operationDescriptions[operation].label}</option>)}
          </select>
        </label>}
        {!recorded && <NumberField label="Position in the retained input" max={keyLimit} value={state.position}
          update={position => edit({ position })} optional />}
        {withHead && pinnedHead === undefined && <NumberField label="Head index" max={build.n_head - 1} value={String(head)}
          update={head => edit({ head: head === "" ? 0 : Number(head) })} />}
        {state.operation === "qkv_projection" && <label className="field"><span className="field__label">Projection part</span>
          <select className="field__input" value={state.part} onChange={event => edit({ part: event.target.value as OperationDraft["part"] })}>
            <option value="query">Query</option><option value="key">Key</option><option value="value">Value</option>
          </select>
        </label>}
        {needsKey && <NumberField label="Key position" max={keyLimit} value={state.key} update={key => edit({ key })} />}
        {coordinateCount > 0 && <NumberField label={state.operation === "vocabulary_logit" ? "Vocabulary ID" : "Output feature index"}
          max={coordinateCount - 1} value={state.coordinate} update={coordinate => edit({ coordinate })} />}
      </div>
      <p>{layer !== undefined && `Layer ${layer + 1} · `}{withHead && `Head ${head + 1} · `}{description.label}. Indices start at 0. A blank position chooses the last token.</p>
      <div className="architecture-operation__flow">
        <span>{description.from}</span><span>{description.label}</span><span>{description.next}</span>
      </div>
      <p>{description.formula}</p>
      <p>Calculate with fixed saved weights. Dropout passes through during this evaluation, including at saved drop rate {build.dropout}.</p>
      <div className="prompt-actions">
        <button className="button button--primary" type="submit" disabled={pending || !valid || (!retained && !state.text.trim())}>Calculate this cell</button>
        {pending && <button className="button" type="button" onClick={cancel}>Stop reading</button>}
      </div>
    </form>
    {pending && <Loading label="Calculating one operation with the saved model" />}
    {error !== undefined && <div>
      <ErrorState error={error} />
      {!recorded && isStalePromptSource(error) && <button type="button" className="button button--small"
        onClick={() => onReopen?.(pair.primary.step)}>Reopen step {pair.primary.step}</button>}
    </div>}
    {state.receipt && !accessNeeded && <OperationReadout receipt={state.receipt} pair={pair}
      onOpen={cell => { if (state.expires && state.expires > Date.now()) onOpenWeight?.(cell, state.expires); }}
      activeKey={needsKey ? Number(state.key) : undefined}
      onChoose={needsKey ? key => edit({ key: String(key) }) : undefined} />}
    {row?.kind === "operation" && (row.omitted_count > 0 || state.start > 0) && <div className="prompt-actions">
      <button className="button button--small" type="button" disabled={pending || state.start === 0}
        onClick={() => void run(Math.max(0, state.start - 32))}>Read previous operands</button>
      <button className="button button--small" type="button" disabled={pending || state.start + row.terms.length >= row.terms.length + row.omitted_count}
        onClick={() => void run(state.start + 32)}>Read next operands</button>
    </div>}
    <p><Link to="/guides/source/server/modellab/model/gpt.py">Read the native model operation</Link>
      {" · "}<Link to={`/microscope?${view}`} replace={reply !== null}>{recorded ? "Return to the recorded prediction" : "Open the prompt inspector"}</Link></p>
  </section>;
}
