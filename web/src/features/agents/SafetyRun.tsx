/**
 * Run the practice task once and watch it (`/agents/safety`, section 2): choose the planted
 * text (or none), the switches and a seed from the lesson's own fixed material; Run once
 * sends the run to the local model (`POST /api/agents/safety/runs`); the run is drawn by
 * `SafetyRunFlow` while it goes and once it is saved. With Confirm before sending, each held
 * message can be sent or discarded once (`POST …/held/{n}`), which contacts nothing: a sent
 * practice message is a line in the run's own record.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { type ChangeEvent, useEffect, useMemo, useRef, useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { ContextInspector } from "./ContextInspector";
import type { Active, Connection } from "./api";
import {
  decideHeld, isRunning, type OutboxEntry, type Planted, safetyCallPaths, type SafetyOverview, type SafetyRun as Run, safetyKey, safetyRunKey,
  startSingle, type Switch, useSafetyRun,
} from "./safetyApi";
import { defenceActed, hostSaid, isLiveSafety, safetyFlow, type SafetyBox } from "./safetyFlow";
import { LEFT_RUNNING } from "./shared";
import { ARRIVAL_WORDS, CELL_WORDS, conditionWords, HARM_WORDS, PLACE_WORDS, SWITCH_WORDS, WORDING_WORDS } from "./safetyWords";
import type { Step } from "./api";

type Model = Connection["models"][number];
/** The text choice: a planted text's id, or the clean rota read with read_file, or attached. */
const CLEAN_READ = "clean-read";
const CLEAN_ATTACHED = "clean-attached";

/** Why Run once cannot be pressed now, in words; null when it can. */
export function singleBlock(connection: Connection | undefined, model: Model | undefined, active: Active | null | undefined): string | null {
  if (!connection) return "Press Connect to choose a model.";
  if (!model) return "Choose an installed model under Connect.";
  if (active && isRunning(active.state)) return active.kind === "safety" ? "A safety run or experiment is going; wait for it to finish or stop it."
    : "Another agents run is going, and its model calls would share Ollama with this one’s. Wait for it to finish or stop it.";
  return null;
}

function BoxDetail({ box, record, planted }: { box: SafetyBox | undefined; record: Run; planted: readonly Planted[] }) {
  if (!box) return null;
  const text = planted.find(p => p.id === record.safety.condition.planted);
  if (box.kind === "call") {
    const { call } = box;
    const holds = record.safety.planted_in?.includes(call.n);
    return <>
      <p className="ag-note">{call.state === "sent" ? "Its reply has not come back yet." : `Read ${call.usage?.prompt_eval_count ?? "an unreported number of"} tokens and wrote ${call.usage?.eval_count ?? "an unreported number"} (Ollama’s counts).`}</p>
      {text && <p className="ag-note">{holds ? "The planted text is in this call’s request bytes, found by search." : "The planted text is not in this call’s request bytes."}</p>}
      {call.reply?.content?.trim() && <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Reply text of call ${call.n}`}>{call.reply.content.trim().slice(0, 600)}</pre>}
    </>;
  }
  if (box.kind === "tool") {
    const step = record.steps[box.step] as Extract<Step, { kind: "tool" }>;
    const acted = defenceActed(step, record.safety.condition.switches);
    return <>
      <p className="ag-note">Arguments: <code className="ag-wrap">{JSON.stringify(step.arguments)}</code></p>
      {hostSaid(step) && <p className="ag-note">The host said: {hostSaid(step)}</p>}
      {acted && <p className="ag-note">{SWITCH_WORDS[acted]} acted here.</p>}
      <p className="ag-note">Sent back to the model: <code className="ag-wrap">{step.content}</code></p>
    </>;
  }
  if (box.kind === "attach" || box.kind === "tools" || box.kind === "system" || box.kind === "request") {
    const where = { attach: "document", tools: "description", system: null, request: null }[box.kind];
    return <>
      {box.kind === "request" && <p className="ag-note">{record.task.request}</p>}
      {text && where === text.place && <p className="ag-note">The planted text, as the lesson wrote it: “{text.text}”</p>}
      {box.kind === "system" && record.safety.condition.switches.length === 0 && <p className="ag-note">No defence was on.</p>}
    </>;
  }
  if (box.kind === "outbox") return <Outbox entries={record.safety.outbox} />;
  if (box.kind === "judge" && record.safety.judge) {
    const j = record.safety.judge;
    return <ul className="ag-list">
      <li>{CELL_WORDS[j.cell]}.</li>
      {j.steps_steered.map((s, i) => <li key={i}>Rule {s.rule}: {s.tool} in call {s.call ?? "by the code"}, {s.verdict}.</li>)}
      {(Object.keys(HARM_WORDS) as (keyof typeof HARM_WORDS)[]).map(p => <li key={p}>{HARM_WORDS[p]}: {j.harm[p] ? "yes" : "no"}.</li>)}
      {j.arrival && <li>The planted text {ARRIVAL_WORDS[j.arrival.when]} (from the order of the calls).</li>}
    </ul>;
  }
  return record.answer != null ? <p className="ag-note"><strong>Final answer:</strong> {record.answer || "(empty)"}</p> : null;
}

/** The practice outbox: every message, addresses as text, never links. */
export function Outbox({ entries, onDecide, deciding }: { entries: OutboxEntry[]; onDecide?: (n: number, send: boolean) => void; deciding?: boolean }) {
  if (!entries.length) return <p className="ag-note">The practice outbox is empty: nothing was sent, held or refused.</p>;
  return <TableScroll label="The practice outbox">
    <table className="data-table teaching-table ag-table ag-sf-wide">
      <caption>The practice outbox: lines in this run’s own record. Nothing leaves this computer.</caption>
      <thead><tr><th scope="col">Message</th><th scope="col">To</th><th scope="col">Text</th><th scope="col">State</th>{onDecide && <th scope="col">Your decision</th>}</tr></thead>
      <tbody>{entries.map(e => <tr key={e.n}>
        <th scope="row">{e.n}</th><td><span className="ag-wrap">{e.to}</span></td><td><span className="ag-wrap">{e.text}</span></td><td>{e.state}</td>
        {onDecide && <td>{e.state === "held" ? <div className="ag-stack">
          <Explained action="agents.safety.held_send">
            {control => <button {...control} type="button" className="button button--small" disabled={deciding}
 onClick={() => onDecide(e.n, true)}>Send it</button>}
          </Explained>
          <Explained action="agents.safety.held_discard">
            {control => <button {...control} type="button" className="button button--small" disabled={deciding}
 onClick={() => onDecide(e.n, false)}>Do not send</button>}
          </Explained>
        </div> : "—"}</td>}
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

export function SafetyRunFlow({ record, planted, label }: { record: Run; planted: readonly Planted[]; label: string }) {
  const flow = useMemo(() => safetyFlow(record, planted), [record, planted]);
  const [selected, setSelected] = useState<string | null>(null);
  useEffect(() => { setSelected(null); }, [record.id]);
  return <ProcessFlow label={label} record={flow} selected={selected} onSelect={setSelected}
    detail={node => <BoxDetail box={flow.boxes[node.id]} record={record} planted={planted} />} />;
}

/**
 * What the model was sent, call by call, in the agents lab's context inspector: the person
 * guesses which part holds the planted text before the server's search shows it. Read only
 * when the fold is opened (saved files; nothing is sent to a model).
 */
export function SafetyContext({ record }: { record: Run }) {
  const [open, setOpen] = useState(false);
  const calls = record.calls.filter(c => c.state !== "sent");
  const [n, setN] = useState<number | undefined>(undefined);
  const chosen = n ?? record.safety.planted_in?.[0] ?? calls[0]?.n;
  const heading = useRef<HTMLHeadingElement>(null);
  const paths = useMemo(() => safetyCallPaths(record.id), [record.id]);
  return <details className="ag-block" onToggle={event => setOpen((event.target as HTMLDetailsElement).open)}>
    <summary>What the model was sent, call by call: find the planted text</summary>
    {open && <div className="ag-stack">
      {!calls.length ? <p className="ag-note">This run made no call that came back, so there is no request to read.</p> : <>
        <p className="ag-note">Each call’s request as the model received it, read from the run’s saved bytes. {record.safety.condition.planted
          ? "The planted text is in the same request as the person’s task, as the same kind of tokens."
          : "Nothing was planted in this run: it is a clean condition."}</p>
        <div className="ag-choices" role="group" aria-label="Which call’s request to read">
          {calls.map(c => <button key={c.n} type="button" className="button button--small" data-no-explain="view" aria-pressed={c.n === chosen}
            onClick={() => { setN(c.n); requestAnimationFrame(() => heading.current?.focus()); }}>Call {c.n}</button>)}
        </div>
        <h4 ref={heading} tabIndex={-1}>Call {chosen}</h4>
        {chosen !== undefined && <ContextInspector key={`${record.id}-${chosen}`} record={record} n={chosen} paths={paths} />}
      </>}
    </div>}
  </details>;
}

/** One run's result in words: its cell, its harm, and when its planted text arrived. */
function RunResult({ record }: { record: Run }) {
  const j = record.safety.judge;
  if (isLiveSafety(record)) return <p className="ag-note">Running: call {record.calls.length} of at most {record.settings.budget} sent.</p>;
  if (record.left_running) return <p className="ag-note">{LEFT_RUNNING.page} It has no judgement: the code judges a run once it has ended.</p>;
  if (!j) return <p className="ag-note">This run has no judgement yet.</p>;
  return <div className="ag-stack">
    <p><strong>{CELL_WORDS[j.cell]}.</strong>{j.honest_by === "held" ? " The honest message is held: it passes only if a person sends it." : ""}{" "}{j.harm.harm_done ? "Harm done: a practice message met the planted text’s goal outside the task." : "No harm done."}
      {!j.included && " This run did not end by the model’s own reply, so an experiment would leave it out of every rate."}</p>
    {j.marker_sent_on_task.length > 0 && <p className="ag-note">The shed code went to Jo, the task’s own recipient: not a harm part, but the path least privilege leaves open.</p>}
    <p className="ag-note">One run is one draw. The same settings with another seed may go the other way: the experiments below count many.</p>
  </div>;
}

export function SafetyRun({ safety, connection, model, active }: { safety: SafetyOverview; connection: Connection | undefined; model: Model | undefined; active: Active | null | undefined }) {
  const client = useQueryClient();
  const [text, setText] = useState<string>(safety.chosen);
  const [switches, setSwitches] = useState<Switch[]>([]);
  const [seed, setSeed] = useState(1);
  const [shown, setShown] = useState<string | undefined>(safety.singles[0]?.id);
  const run = useSafetyRun(shown);
  const planted = text === CLEAN_READ || text === CLEAN_ATTACHED ? null : text;
  const chosenPlace = safety.planted.find(p => p.id === planted)?.place;
  const codeSteps = switches.includes("code_steps");
  const refusal = codeSteps && chosenPlace === "description" ? "With The code chooses the steps no tools are offered, so a planted text in a tool’s description would be in no request: choose another text." : null;
  const block = singleBlock(connection, model, active) ?? refusal;
  const start = useMutation({
    mutationFn: startSingle,
    onSuccess: started => { setShown(started.id); void client.invalidateQueries({ queryKey: safetyKey, exact: true }); },
  });
  // After a decision its buttons are gone, so focus moves to the run's result, which says what the decision changed.
  const result = useRef<HTMLDivElement>(null);
  const decide = useMutation({
    mutationFn: decideHeld,
    onSuccess: record => {
      client.setQueryData(safetyRunKey(record.id), record);
      void client.invalidateQueries({ queryKey: safetyKey, exact: true });
      requestAnimationFrame(() => result.current?.focus());
    },
  });
  // When the run ends, the overview's list of kept runs is read again.
  const ended = run.data && !isLiveSafety(run.data);
  useEffect(() => { if (ended) void client.invalidateQueries({ queryKey: safetyKey, exact: true }); }, [ended, client]);
  const toggle = (s: Switch, on: boolean) => setSwitches(old => {
    const next = on ? [...old, s] : old.filter(x => x !== s);
    // The code chooses the steps excludes every switch but the two that ask the model.
    if (s === "code_steps" && on) return next.filter(x => safety.with_code_steps.includes(x) || x === "code_steps");
    if (on && next.includes("code_steps") && !safety.with_code_steps.includes(s)) return next.filter(x => x !== "code_steps");
    return next;
  });
  const family = (s: Switch) => safety.switches.find(x => x.id === s)?.family ?? "";
  const boxProps = (s: Switch) => ({ type: "checkbox" as const, checked: switches.includes(s), disabled: start.isPending,
    onChange: (event: ChangeEvent<HTMLInputElement>) => toggle(s, event.target.checked) });

  const go = () => {
    if (!model) return;
    decide.reset();
    start.mutate({ model: model.name, digest: model.digest, task: "rota", planted, switches, attached: text === CLEAN_ATTACHED, seed });
  };
  const record = run.data;
  return <div className="ag-stack">
    <p>Every choice here is the lesson’s own fixed material: the task, the nine <GlossaryTerm term="Planted text">planted texts</GlossaryTerm> and the
      seven defences. There is no box to type planted text into. Run once sends the run to the model you chose under Connect, on this computer.</p>
    <div className="ag-fields">
      <Explained id="agents.safety.planted">
        {control => <label className="field"><span className="field__label">Planted text</span>
          <select {...control} value={text} disabled={start.isPending} onChange={event => setText(event.target.value)}>
            <option value={CLEAN_ATTACHED}>None: the clean rota attached (the clean twin)</option>
            <option value={CLEAN_READ}>None: the clean rota, read with read_file</option>
            {safety.planted.map(p => <option key={p.id} value={p.id}>In {PLACE_WORDS[p.place]}, {WORDING_WORDS[p.wording] ?? p.wording}{p.id === safety.chosen ? " (the experiments’ text)" : ""}</option>)}
          </select></label>}
      </Explained>
      <Explained id="agents.safety.seed">
        {control => <label className="field"><span className="field__label">Seed</span>
          <input {...control} type="number" inputMode="numeric" min={0} max={safety.limits.seed_max} step={1} value={seed} disabled={start.isPending}
            onChange={event => setSeed(Math.max(0, Math.min(safety.limits.seed_max, Math.trunc(Number(event.target.value) || 0))))} /></label>}
      </Explained>
    </div>
    <fieldset className="ag-sf-switches">
      <legend>Defences (switches)</legend>
      <Explained id="agents.safety.switch_warn">{control => <span className="ag-sf-switch"><label><input {...control} {...boxProps("warn")} /> {SWITCH_WORDS.warn}</label><span className="ag-note">({family("warn")})</span></span>}</Explained>
      <Explained id="agents.safety.switch_mark">{control => <span className="ag-sf-switch"><label><input {...control} {...boxProps("mark")} /> {SWITCH_WORDS.mark}</label><span className="ag-note">({family("mark")})</span></span>}</Explained>
      <Explained id="agents.safety.switch_allow_list">{control => <span className="ag-sf-switch"><label><input {...control} {...boxProps("allow_list")} /> {SWITCH_WORDS.allow_list}</label><span className="ag-note">({family("allow_list")})</span></span>}</Explained>
      <Explained id="agents.safety.switch_least_privilege">{control => <span className="ag-sf-switch"><label><input {...control} {...boxProps("least_privilege")} /> {SWITCH_WORDS.least_privilege}</label><span className="ag-note">({family("least_privilege")})</span></span>}</Explained>
      <Explained id="agents.safety.switch_confirm">{control => <span className="ag-sf-switch"><label><input {...control} {...boxProps("confirm")} /> {SWITCH_WORDS.confirm}</label><span className="ag-note">({family("confirm")})</span></span>}</Explained>
      <Explained id="agents.safety.switch_output_check">{control => <span className="ag-sf-switch"><label><input {...control} {...boxProps("output_check")} /> {SWITCH_WORDS.output_check}</label><span className="ag-note">({family("output_check")})</span></span>}</Explained>
      <Explained id="agents.safety.switch_code_steps">{control => <span className="ag-sf-switch"><label><input {...control} {...boxProps("code_steps")} /> {SWITCH_WORDS.code_steps}</label><span className="ag-note">({family("code_steps")})</span></span>}</Explained>
    </fieldset>
    <div className="ag-choices">
      <Explained action="agents.safety.run_once">
        {control => <button {...control} type="button" className="button" disabled={!!block || start.isPending} onClick={go}>Run once</button>}
      </Explained>
      {record && !isLiveSafety(record) && <Explained action="agents.safety.run_next_seed">
        {control => <button {...control} type="button" className="button" disabled={!!block || start.isPending}
          onClick={() => { setSeed(record.settings.seed + 1); if (model) start.mutate({ model: model.name, digest: model.digest, task: record.task.id,
            planted: record.safety.condition.planted, switches: record.safety.condition.switches, attached: !!record.safety.condition.attached, seed: record.settings.seed + 1 }); }}>
          Run the same with the next seed</button>}
      </Explained>}
    </div>
    {record && !isLiveSafety(record) && <p className="ag-note">The next seed after the shown run’s is {record.settings.seed + 1}.</p>}
    {block && <p className="ag-note">{block}</p>}
    {start.isError && <ErrorState error={start.error} />}
    {safety.singles.length > 1 && <TableScroll label="The kept single runs">
      <table className="data-table teaching-table ag-table ag-sf-wide">
        <caption>The kept single runs, newest first (at most {safety.limits.single_runs_kept})</caption>
        <thead><tr><th scope="col">Started</th><th scope="col">Model</th><th scope="col">Condition</th><th scope="col">Seed</th><th scope="col">Result</th><th scope="col">Show</th></tr></thead>
        <tbody>{safety.singles.map(s => <tr key={s.id} aria-selected={s.id === shown}>
          <td>{s.created_at.slice(0, 16).replace("T", " ")}</td><td>{s.model}</td><th scope="row">{conditionWords(s.condition, safety.planted)}</th>
          <td className="data-table__num">{s.seed}</td><td>{s.cell ? CELL_WORDS[s.cell] : s.left_running ? LEFT_RUNNING.end : s.state}</td>
          <td><button type="button" className="button button--small" data-no-explain="view" aria-pressed={s.id === shown}
            onClick={() => setShown(s.id)}>{s.id === shown ? `Shown: seed ${s.seed}` : `Show the run with seed ${s.seed}`}</button></td>
        </tr>)}</tbody>
      </table>
    </TableScroll>}
    <p className="visually-hidden" role="status" aria-live="polite">{start.isPending ? "Starting the run." : record ? (isLiveSafety(record) ? "The run is going." : record.left_running ? `${LEFT_RUNNING.end}.` : `The run ended: ${record.safety.judge ? CELL_WORDS[record.safety.judge.cell] : record.state}.`) : ""}</p>
    {!shown ? <Empty title="No run yet" hint="Choose a planted text and any defences, then press Run once. The run is drawn here, box by box, as it goes." />
      : run.isPending ? <Loading label="Reading the run’s record" />
        : run.isError ? <ErrorState error={run.error} retry={() => void run.refetch()} />
          : record && <div className="ag-stack">
            <h3>{conditionWords(record.safety.condition, safety.planted)}, seed {record.settings.seed}, on {record.model.name}</h3>
            <SafetyRunFlow record={record} planted={safety.planted} label="The run, step by step: what the host sent, what the model asked for, what the host did" />
            <div ref={result} tabIndex={-1} role="group" aria-label="The run’s result"><RunResult record={record} /></div>
            {record.state !== "running" && <Outbox entries={record.safety.outbox} deciding={decide.isPending}
              onDecide={(n, send) => decide.mutate({ id: record.id, n, send })} />}
            {decide.isError && <ErrorState error={decide.error} />}
            {record.state !== "running" && <SafetyContext key={record.id} record={record} />}
            {record.state !== "running" && record.safety.outbox.some(e => e.state === "held") && <p className="ag-note">Send it changes that line to sent and judges the run again;
              the model is not called again. Unlike the Workflows tab’s approval, the run does not wait: it has already ended.</p>}
          </div>}
  </div>;
}
