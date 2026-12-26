import { useEffect, useId, useRef, useState, type FormEvent, type RefObject } from "react";
import { useLimits } from "../../../api/limits";
import { describedBy } from "../../../components/GenerationSettings";
import { fitsTextLimit, TextLimitNote } from "../../../components/TextLimitNote";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../../api/client";
import { Explained } from "../../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { useAccessRequired } from "../../../api/accessSession";
import { readChatHandoffKey } from "../../chat/chatHandoff";
import { microscopeSearch } from "../paths";
import { readRecordedPrompt } from "../prompt/recordedPrompt";
import { isStalePromptSource, observePrompt, type Operation, type OperationView, type PromptBuild, type PromptInput,
  type PromptObservation, type SavedWeightCell } from "../prompt/promptApi";
import type { PromptPlaybackDraft } from "../prompt/PromptPanel";
import { canReadSavedEvidence, type MicroscopeSelectionPair } from "../selection";
import { OperationReadout } from "./OperationReadout";
import { operationChoices, operationDescriptions, selectionLimits } from "./operations";
import { partNumber } from "../../../components/partNumbers";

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

export function OperationPanel({ node, build, pair, draft, prompt, recorded, onDeadline, onRetain, onOpenWeight, onReopen, onPrivateRefusal }: Props) {
  const { operations, layer, pinnedHead } = operationChoices(node);
  const preferred = operations[0]!;
  const id = useId();
  // The route counts UTF-8 bytes (`GET /api/limits`), so the page counts the same.
  const textLimit = useLimits().data?.text.prompt;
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

  const textOver = !recorded && !retained && !!textLimit && !fitsTextLimit(state.text, textLimit);
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (textOver) return;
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
        : retained ? <><p>Using the same {retained.ids.length} retained token IDs.</p>
          <Explained action="microscope.operation.different_input">
            {control => <button {...control} className="button button--small" type="button"
              onClick={() => { setExpired(false); edit({ retained: undefined, position: "", key: "0" }); }}>Use different input</button>}
          </Explained></>
        : <Explained id="microscope.operation.text">
          {control => <><label className="field"><span className="field__label">Input text</span>
            <textarea {...control} className="field__input" required rows={2} value={state.text}
              aria-invalid={textOver || undefined} aria-describedby={describedBy(control, textLimit && `${id}-count`)}
              onChange={event => { setExpired(false); edit({ text: event.target.value }); }} />
          </label>
          {textLimit && <TextLimitNote id={`${id}-count`} text={state.text} limit={textLimit} />}</>}
        </Explained>}
      {!recorded && !retained && <Explained id="microscope.operation.suffix">
        {control => <div>
          <label className="prompt-option">
            <input {...control} type="checkbox" checked={state.suffix} onChange={event => edit({ suffix: event.target.checked })} />
            If the input is longer, take the last tokens
          </label>
          <p>This saved model reads up to {limit} tokens at once.</p>
        </div>}
      </Explained>}
      {expired && !recorded && <p role="status">The previous input and calculation have expired. Enter an input again.</p>}
      <div className="architecture-operation__fields">
        {operations.length > 1 && <Explained id="microscope.operation.operation">
          {control => <label className="field"><span className="field__label">Operation</span>
            <select {...control} className="field__input" value={state.operation}
              onChange={event => edit({ operation: event.target.value as Operation, coordinate: "0", start: 0 })}>
              {operations.map(operation => <option value={operation} key={operation}>{operationDescriptions[operation].label}</option>)}
            </select>
          </label>}
        </Explained>}
        {!recorded && <Explained id="microscope.operation.position">
          {control => <label className="field">
            <span className="field__label">Position in the retained input</span>
            <input {...control} className="field__input" type="number" min={0} max={keyLimit} required={false} value={state.position}
              onChange={event => edit({ position: event.target.value })} />
          </label>}
        </Explained>}
        {withHead && pinnedHead === undefined && <Explained id="microscope.operation.head">
          {control => <label className="field">
            <span className="field__label">Head index</span>
            <input {...control} className="field__input" type="number" min={0} max={build.n_head - 1} required={true} value={String(head)}
              onChange={event => edit({ head: event.target.value === "" ? 0 : Number(event.target.value) })} />
          </label>}
        </Explained>}
        {state.operation === "qkv_projection" && <Explained id="microscope.operation.part">
          {control => <label className="field"><span className="field__label">Projection part</span>
            <select {...control} className="field__input" value={state.part} onChange={event => edit({ part: event.target.value as OperationDraft["part"] })}>
              <option value="query">Query</option><option value="key">Key</option><option value="value">Value</option>
            </select>
          </label>}
        </Explained>}
        {needsKey && <Explained id="microscope.operation.key">
          {control => <label className="field">
            <span className="field__label">Key position</span>
            <input {...control} className="field__input" type="number" min={0} max={keyLimit} required={true} value={state.key}
              onChange={event => edit({ key: event.target.value })} />
          </label>}
        </Explained>}
        {coordinateCount > 0 && (state.operation === "vocabulary_logit"
          ? <Explained id="microscope.operation.vocabulary_id">
          {control => <label className="field">
            <span className="field__label">Vocabulary ID</span>
            <input {...control} className="field__input" type="number" min={0} max={coordinateCount - 1} required={true} value={state.coordinate}
              onChange={event => edit({ coordinate: event.target.value })} />
          </label>}
        </Explained>
          : <Explained id="microscope.operation.feature">
          {control => <label className="field">
            <span className="field__label">Output feature index</span>
            <input {...control} className="field__input" type="number" min={0} max={coordinateCount - 1} required={true} value={state.coordinate}
              onChange={event => edit({ coordinate: event.target.value })} />
          </label>}
        </Explained>)}
      </div>
      <p>{layer !== undefined && `Layer ${partNumber(layer)} · `}{withHead && `Head ${partNumber(head)} · `}{description.label}. Indices start at 0. A blank position chooses the last token.</p>
      <div className="architecture-operation__flow">
        <span>{description.from}</span><span>{description.label}</span><span>{description.next}</span>
      </div>
      <p>{description.formula}</p>
      <p>Calculate with fixed saved weights. Dropout passes through during this evaluation, including at saved drop rate {build.dropout}.</p>
      <div className="prompt-actions">
        <Explained action="microscope.operation.calculate">
          {control => <button {...control} className="button button--primary" type="submit" disabled={pending || !valid || textOver || (!retained && !state.text.trim())}>Calculate this cell</button>}
        </Explained>
        {pending && <Explained action="microscope.operation.stop">
          {control => <button {...control} className="button" type="button" onClick={cancel}>Stop reading</button>}
        </Explained>}
      </div>
    </form>
    {pending && <Loading label="Calculating one operation with the saved model" />}
    {error !== undefined && <div>
      <ErrorState error={error} />
      {!recorded && isStalePromptSource(error) && <Explained action="microscope.saved.reopen">
        {control => <button {...control} type="button" className="button button--small"
          onClick={() => onReopen?.(pair.primary.step)}>{`Reopen step ${pair.primary.step}`}</button>}
      </Explained>}
    </div>}
    {state.receipt && !accessNeeded && <OperationReadout receipt={state.receipt} pair={pair}
      onOpen={cell => { if (state.expires && state.expires > Date.now()) onOpenWeight?.(cell, state.expires); }}
      activeKey={needsKey ? Number(state.key) : undefined}
      onChoose={needsKey ? key => edit({ key: String(key) }) : undefined} />}
    {row?.kind === "operation" && (row.omitted_count > 0 || state.start > 0) && <div className="prompt-actions">
      <Explained action="microscope.operation.previous">
        {control => <button {...control} className="button button--small" type="button" disabled={pending || state.start === 0}
          onClick={() => void run(Math.max(0, state.start - 32))}>Read previous operands</button>}
      </Explained>
      <Explained action="microscope.operation.next">
        {control => <button {...control} className="button button--small" type="button" disabled={pending || state.start + row.terms.length >= row.terms.length + row.omitted_count}
          onClick={() => void run(state.start + 32)}>Read next operands</button>}
      </Explained>
    </div>}
    <p><Link to="/guides/source/server/modellab/model/gpt.py">Read the native model operation</Link>
      {" · "}<Link to={`/microscope?${view}`} replace={reply !== null}>{recorded ? "Return to the recorded prediction" : "Open the prompt inspector"}</Link></p>
  </section>;
}
