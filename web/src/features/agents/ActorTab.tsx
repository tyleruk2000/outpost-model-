/**
 * An agent that sleeps (`/agents/actor`): one named agent whose whole state is a folder of
 * small files, with no process between messages; each wake is a new process that reads
 * the folder, handles the mailbox one message at a time, writes everything back and exits,
 * and a real kill of that process is carried on from the turn's journal.
 *
 * Opening the tab reads the agents' files only (GETs); Ollama is contacted only by Send
 * and wake, Deliver due timers and Wake to carry on (or Wake the agent), each a button.
 * Server: `server/modellab/agents/actor_*.py`.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { type RefObject, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LOCAL_ONLY_BLOCKED } from "../../components/OllamaLocalOnly";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { charCount, formatBytes, formatCount } from "../../components/format";
import { ActorElsewhere } from "./ActorElsewhere";
import { ActorIdea } from "./ActorIdea";
import { ActorRecorded } from "./ActorRecorded";
import { MailboxTable, TimersTable, dueByClock } from "./ActorMailbox";
import { ActorState } from "./ActorState";
import { TurnDetail, TurnList, UnfinishedTurn } from "./ActorTurns";
import { ActorWakes } from "./ActorWakes";
import { type ActorsOverview, type ActorSummary, type ActorView, actorKey, actorsBase, actorsKey, type CrashPoint, createActor, deliverTimers,
  discardTurn, sendMessage, stopProcess, type TurnRecordPart, useActor, useActorCheck, useActors, wakeActor } from "./actorApi";
import { CRASH_WORDS, endedWords } from "./actorWords";
import { type Connection, type Overview, overviewKey, type RunRecord, useRun } from "./api";
import { verdictWord } from "./shared";

const NAME = /^[a-z][a-z0-9-]{1,31}$/;

const STATE_WORDS: Record<ActorSummary["state"], string> = {
  asleep: "Asleep: no process", awake: "Awake", crashed: "Crashed or stopped mid-turn", locked: "Held by another process", damaged: "Damaged",
};

function summaryWords(a: ActorSummary): string {
  if (a.state === "awake") return a.held?.pid ? `Awake (process ${a.held.pid})` : "Awake";
  if (a.state === "damaged") return a.damaged?.length ? `Damaged: ${a.damaged.join(", ")}` : `Damaged${a.error ? `: ${a.error.message}` : ""}`;
  return STATE_WORDS[a.state];
}

/** Says when a wake starts and when it ends, once each: not on every poll. */
function useWakeAnnouncement(view: ActorView | undefined): string {
  const [said, setSaid] = useState("");
  const last = view?.wakes.at(-1);
  const key = view ? `${view.actor?.name}|${view.state}|${last?.n ?? 0}|${last?.outcome ?? ""}` : "";
  const before = useRef<{ name?: string; state?: string; wake?: number } | null>(null);
  useEffect(() => {
    if (!view) return;
    const was = before.current;
    const name = view.actor?.name;
    if (was && was.name === name) {
      if (view.state === "awake" && was.state !== "awake") setSaid(`Wake ${view.held?.wake ?? last?.n ?? ""} started: a new process is reading ${name}’s files.`);
      else if (view.state !== "awake" && was.state === "awake" && last) setSaid(`Wake ${last.n} ended. ${endedWords(last)}.`);
    }
    before.current = { name, state: view.state, wake: last?.n };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  return said;
}

/** Delete the chosen agent through the shared preview and confirmation (server: the `agent-actor` kind). Stays drawn, so its line outlives the agent. */
function DeleteActor({ name, onGone }: { name: string | undefined; onGone: () => void }) {
  const client = useQueryClient();
  const [done, setDone] = useState<string | null>(null);
  const line = useRef<HTMLParagraphElement>(null);
  useEffect(() => { if (name) setDone(null); }, [name]);
  useLayoutEffect(() => { if (done && !name) line.current?.focus(); }, [done, name]);
  if (!name) return done ? <p className="ag-note" role="status" tabIndex={-1} ref={line}>{done}</p> : null;
  const routes = serverDeletion("agent-actor", name);
  return <ConfirmDeletion key={name} label="Delete this agent" title="Delete this agent that sleeps?" level={3} load={routes.load} confirm={routes.confirm}
    describe={() => <p>The agent’s folder goes, with every file listed in its state, and each of its turns’ saved runs with their requests, replies and journals.</p>}
    keeps={<p>Other agents, other saved runs and the models in Ollama are kept.</p>}
    onDeleted={(preview, result) => {
      const reported = (result ?? {}) as { bytes?: number; files?: number };
      const bytes = reported.bytes ?? preview.bytes;
      setDone(`Deleted ${preview.items.map(i => i.name).join(", ")}${bytes == null ? "" : ` (${formatBytes(bytes)})`}.`);
      client.removeQueries({ queryKey: actorKey(name) });
      void client.invalidateQueries({ queryKey: actorsKey });
      void client.invalidateQueries({ queryKey: overviewKey });
      void client.invalidateQueries({ queryKey: ["storage"] });
      onGone();
    }} />;
}

type TurnRun = RunRecord & { actor?: TurnRecordPart };

/** While awake: the unfinished turn's steps as its record is saved, read from the turn's run every 0.7 s. */
function LiveTurn({ runId }: { runId: string }) {
  const run = useRun(runId);
  if (run.isPending) return <Loading label="Reading the turn’s record" />;
  if (run.isError) return <ErrorState error={run.error} retry={() => void run.refetch()} />;
  const record = run.data as TurnRun;
  const attempt = record.actor?.attempts.at(-1);
  return <div className="ag-stack">
    <p>Turn {record.actor?.turn}{attempt ? `, attempt ${attempt.n}: ${attempt.sent} model call${attempt.sent === 1 ? "" : "s"} sent and ${attempt.replayed} replayed from the journal so far` : ""}.</p>
    {record.steps.length > 0 && <ol className="ag-live__steps" aria-label="The turn’s steps so far">{record.steps.map((s, i) => <li key={i}>
      {s.kind === "model_call" ? `Model call ${s.call}` : s.kind === "tool" ? `${s.tool}: ${verdictWord[s.verdict]}${(s as { replayed?: boolean }).replayed ? " (replayed from the journal)" : ""}` : s.kind}</li>)}</ol>}
  </div>;
}

export function ActorTab({ overview, connection, model }: { overview: Overview; connection: Connection | undefined;
  model: Connection["models"][number] | undefined }) {
  const client = useQueryClient();
  const actors = useActors();
  const [params, setParams] = useSearchParams();
  const list = actors.data?.actors ?? [];
  const chosenName = params.get("actor") ?? list[0]?.name;
  const selected = list.some(a => a.name === chosenName) || params.get("actor") ? chosenName ?? undefined : undefined;
  const actor = useActor(selected);
  const view = actor.data;
  const example = actors.data?.example;
  const limits = actors.data?.limits;
  const [name, setName] = useState("");
  const [text, setText] = useState<string | null>(null);
  const [crash, setCrash] = useState<CrashPoint | "">("");
  const [said, setSaid] = useState<string | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const announced = useWakeAnnouncement(view);
  const status = useRef<HTMLDivElement>(null);
  const stateHeading = useRef<HTMLHeadingElement>(null);
  // The agent just made: its state heading takes focus once it is drawn (which may be after a slow render, so not in a fixed frame).
  const focusMade = useRef<string | null>(null);
  useLayoutEffect(() => {
    if (focusMade.current && view?.actor?.name === focusMade.current && stateHeading.current) {
      stateHeading.current.focus();
      focusMade.current = null;
    }
  });
  const message = text ?? example?.message ?? "";
  const nameValue = name || (example && !list.some(a => a.name === example.actor) ? example.actor : "");

  const set = (patch: Record<string, string | null>) => setParams(old => {
    const next = new URLSearchParams(old);
    for (const [k, v] of Object.entries(patch)) if (v == null) next.delete(k); else next.set(k, v);
    return next;
  });
  const settle = (next: ActorView | undefined, words: string) => {
    if (next?.actor) client.setQueryData(actorKey(next.actor.name), next);
    void client.invalidateQueries({ queryKey: actorsKey });
    void client.invalidateQueries({ queryKey: overviewKey });
    setSaid(words);
    status.current?.focus();
  };
  const point = (c: CrashPoint | "") => c ? ` with the crash point “${CRASH_WORDS[c]}”` : " with no crash point";
  const route = selected ? `${actorsBase}/${selected}` : "";

  const create = useMutation({ mutationFn: createActor, onSuccess: (next) => {
    client.setQueryData(actorKey(next.actor!.name), next);
    client.setQueryData<ActorsOverview>(actorsKey, old => old ? { ...old, actors: [...old.actors, { name: next.actor!.name, model: next.actor!.model,
      created_at: next.actor!.created_at, state: next.state, held: null, pending: 0, due: 0, damaged: [] }] } : old);
    void client.invalidateQueries({ queryKey: actorsKey });
    set({ actor: next.actor!.name, turn: null, call: null });
    setName("");
    setSaid(`Sent POST ${actorsBase} with the name ${next.actor!.name} and the model ${next.actor!.model.name}: the folder and actor.json were made. Nothing was sent to Ollama.`);
    focusMade.current = next.actor!.name;
  } });
  const leave = useMutation({ mutationFn: sendMessage, onSuccess: (r) => settle(r.actor,
    `Sent POST ${route}/messages with wake false: message ${r.message} was written to the mailbox. Nothing was sent to Ollama.`) });
  const send = useMutation({ mutationFn: sendMessage, onSuccess: (r, sent) => settle(r.actor,
    `Sent POST ${route}/messages with wake true${point(sent.crash_at ?? "")}: message ${r.message} was written to the mailbox and wake ${r.wake?.n ?? ""} started.`) });
  const deliver = useMutation({ mutationFn: deliverTimers, onSuccess: (r, sent) => settle(r.actor,
    `Sent POST ${route}/deliver${point(sent.crash_at ?? "")}: ${r.delivered.length} due timer${r.delivered.length === 1 ? "" : "s"} put in the mailbox as message${r.delivered.length === 1 ? "" : "s"} ${r.delivered.join(", ")}, and wake ${r.wake.n} started.`) });
  const wake = useMutation({ mutationFn: wakeActor, onSuccess: (r, sent) => settle(r.actor,
    `Sent POST ${route}/wake${point(sent.crash_at ?? "")}: wake ${r.wake.n} started.`) });
  const stop = useMutation({ mutationFn: stopProcess, onSuccess: (r) => settle(r.actor,
    `Sent DELETE ${route}/process: the lab is ending the wake’s process group (SIGTERM, then SIGKILL to whatever of it is left, at most a quarter of a second later).`) });
  const discard = useMutation({ mutationFn: discardTurn, onSuccess: (r) => settle(r.actor,
    `Sent POST ${route}/discard: message ${r.discarded} was marked discarded. Every file is kept, and nothing was sent to Ollama.`) });
  const pending = create.isPending || leave.isPending || send.isPending || deliver.isPending || wake.isPending || stop.isPending || discard.isPending;
  const failed = [leave, send, deliver, wake, stop, discard].find(m => m.isError);
  useEffect(() => { for (const m of [leave, send, deliver, wake, stop, discard]) m.reset(); setSaid(null); }, [selected]); // eslint-disable-line react-hooks/exhaustive-deps

  const busyOther = !!overview.active && ["running", "stopping"].includes(overview.active.state) && (overview.active.kind as string) !== "actor";
  const otherAwake = actors.data?.held && actors.data.held.name !== selected ? actors.data.held.name : null;
  // Named before Connect: while any run or wake goes, Connect itself is disabled.
  const wakeBlocked = !view ? "Choose an agent first."
    : view.state === "awake" ? "The agent is awake. Wait for it to go back to sleep, or stop its process."
      : otherAwake ? `Another agent (${otherAwake}) is awake: the agents lab runs one wake at a time.`
        : busyOther ? "Another agents lab run is going. Wait for it or stop it."
          : view.state === "locked" ? "Another process holds this agent’s lock. Wait for it to end itself, then wake the agent."
            : view.state === "damaged" ? `A damaged file (${view.damaged.join(", ")}) stops every wake before any call. Delete the agent, or mend the file by hand.`
              : !connection ? "Connect to the local Ollama first: a wake asks it which models are installed before the agent’s process sends its chats."
                : !connection.local_only_attested ? LOCAL_ONLY_BLOCKED : null;
  // Only a note: the server asks Ollama again when a wake is pressed, and refuses with ollama_model_missing or ollama_model_changed.
  const own = view?.actor?.model;
  const listed = own && connection ? connection.models.find(m => m.name === own.name) : undefined;
  const modelNote = !own || !connection ? null
    : !listed ? `Connect does not list ${own.name}, the model this agent was made with, so a wake may be refused: the lab does not download models.`
      : listed.digest !== own.digest ? `${own.name} in Ollama now has another digest than the one this agent was made with, so a wake will be refused: an agent keeps the model it was made with. Make a new agent to use the new one.`
        : null;
  const createBlocked = !actors.data ? "Opening the list of agents." : list.length >= (limits?.actors ?? 8)
    ? `The lab keeps at most ${limits?.actors ?? 8} agents that sleep. Delete one to make another.`
    : !connection ? (overview.active && ["running", "stopping"].includes(overview.active.state)
      ? "Connect is unavailable while an agents lab run or wake is going. When it ends, connect and choose a model: the agent keeps the model it is made with."
      : "Connect to the local Ollama and choose a model first: the agent keeps the model it is made with. Making it sends nothing.")
      : !model ? "Choose an installed model first: the agent keeps the model it is made with."
        : !NAME.test(nameValue) ? "A name is 2 to 32 lower-case letters, digits and hyphens, starting with a letter."
          : list.some(a => a.name === nameValue) ? "There is an agent with this name already." : null;
  const length = charCount(message);
  const messageBlocked = !message.trim() ? "Write a message first."
    : length > (limits?.message_chars ?? 500) ? `A message is at most ${limits?.message_chars ?? 500} characters; this one is ${formatCount(length)}.`
      : view?.full.mailbox ? `The mailbox already holds ${limits?.waiting ?? 32} waiting messages. Wake the agent to handle them first.` : null;
  const dueNow = view ? dueByClock(view, elapsed) : false;
  const open = view?.open_turn;
  const awake = view?.state === "awake";
  const waiting = view?.pending.length ?? 0;
  const crashText = crash ? ` On a turn’s first attempt, that process sends itself SIGKILL ${CRASH_WORDS[crash].charAt(0).toLowerCase()}${CRASH_WORDS[crash].slice(1)}.` : "";
  const checkVersion = view ? `${view.wakes.length}|${view.turns_total}|${view.sizes.total}` : "";
  const check = useActorCheck(selected, checkVersion, !!view && !awake && view.turns.some(t => t.state === "handled"));

  return <div className="ag-actor">
    <section className="ag-panel" aria-labelledby="ag-actor-what">
      <h2 id="ag-actor-what">2. What this is for</h2>
      <ActorIdea />
    </section>

    <section className="ag-panel" aria-labelledby="ag-actor-make">
      <h2 id="ag-actor-make">3. Make an agent that sleeps</h2>
      <p>Making one writes its folder and <code>actor.json</code> (its name, the model chosen under Connect and that model’s digest). Nothing is sent to
        Ollama. The worked example below uses the name <code>{example?.actor ?? "greenhouse-keeper"}</code> and {example?.model ?? "qwen3:1.7b"}; a smaller model
        may well fail at choosing tools, and the page shows that as it happens. Its message asks for the memory and for a timer whose note says to
        look up the notes, work out the litres and post them; one tool runs per reply. On the owner’s Mac, by the code check, qwen3:1.7b passed in 1 of 5 runs
        (that run never looked up the water per plant) and qwen3:0.6b in none. Those runs were the same requests again, so neither count has an interval.</p>
      {actors.isPending ? <Loading label="Reading the agents’ folders" />
        : actors.isError ? <ErrorState error={actors.error} retry={() => void actors.refetch()} />
          : <>
            {!list.length ? <Empty title="No agents yet: make one" hint="Connect to the local Ollama, choose a model, keep the name or write another, and press Create." />
              : <TableScroll label="The agents that sleep">
                <table className="data-table teaching-table ag-table">
                  <caption>The agents, read from their folders ({list.length} of at most {limits?.actors ?? 8})</caption>
                  <thead><tr><th scope="col">Agent</th><th scope="col">Model</th><th scope="col">State</th><th scope="col">Waiting</th><th scope="col">Timers due</th><th scope="col">Show</th></tr></thead>
                  <tbody>{list.map(a => <tr key={a.name} aria-selected={a.name === selected ? true : undefined}>
                    <th scope="row"><code>{a.name}</code></th><td>{a.model?.name ?? "—"}</td><td>{summaryWords(a)}</td>
                    <td className="data-table__num">{a.pending ?? "—"}</td><td className="data-table__num">{a.due ?? "—"}</td>
                    <td><button type="button" className="button button--small" data-no-explain="selection" aria-pressed={a.name === selected}
                      aria-label={`Show the agent ${a.name}`} onClick={() => set({ actor: a.name, turn: null, call: null })}>Show</button></td></tr>)}</tbody>
                </table>
              </TableScroll>}
            <div className="ag-fields">
              <Explained id="agents.actor.name">
                {control => <label className="field"><span className="field__label">Name</span>
                  <input {...control} type="text" value={nameValue} maxLength={32} autoComplete="off" spellCheck={false}
                    onChange={event => setName(event.target.value)} /></label>}
              </Explained>
            </div>
            <Explained action="agents.actor.create">
              {control => <button {...control} type="button" className="button button--primary" disabled={!!createBlocked || pending}
                onClick={() => model && create.mutate({ name: nameValue, model: model.name, digest: model.digest })}>Create</button>}
            </Explained>
            <p className="ag-note">{createBlocked ?? `Will make agents/actors/${nameValue}/ with actor.json naming ${model?.name}. Nothing is sent to Ollama.`}</p>
            {create.isPending && <Loading label="Making the agent’s folder" />}
            {create.isError && <ErrorState error={create.error} />}
          </>}
      <p className="ag-note">What happened when the worked example was run for real is kept apart from your agents, further down, in{" "}
        <a href="#ag-actor-recorded">Recorded on the owner’s Mac</a>.</p>
      <DeleteActor name={selected && view ? selected : undefined} onGone={() => set({ actor: null, turn: null, call: null })} />
    </section>

    {!selected ? <section className="ag-panel" aria-labelledby="ag-actor-none">
      <h2 id="ag-actor-none">4. The agent’s state, messages, timers and wakes</h2>
      <Empty title={list.length ? "No agent chosen" : "No agents yet: make one"} hint={list.length ? "Choose Show beside an agent above." : "Make one above to see its folder here."} />
    </section> : actor.isPending ? <section className="ag-panel" aria-label="The agent’s state"><Loading label={`Reading ${selected}’s files`} /></section>
      : actor.isError ? <section className="ag-panel" aria-label="The agent’s state"><ErrorState error={actor.error} retry={() => void actor.refetch()} /></section>
        : view && <>
          <section className="ag-panel" aria-labelledby="ag-actor-state">
            <h2 id="ag-actor-state" ref={stateHeading} tabIndex={-1}>4. The state folder of <code>{selected}</code></h2>
            <p className="visually-hidden" role="status" aria-live="polite">{announced}</p>
            <ActorState view={view} />
            <ExampleProgress view={view} check={check.data} />
            {check.isError && <ErrorState error={check.error} retry={() => void check.refetch()} />}
          </section>

          <section className="ag-panel" aria-labelledby="ag-actor-send">
            <h2 id="ag-actor-send">5. Send it a message</h2>
            <MailboxTable view={view} />
            <Explained id="agents.actor.message">
              {control => <label className="field"><span className="field__label">Message</span>
                <textarea {...control} className="ag-actor-message" value={message} maxLength={(limits?.message_chars ?? 500) * 2}
                  onChange={event => setText(event.target.value)} /></label>}
            </Explained>
            <p className="ag-note">{formatCount(length)} of {limits?.message_chars ?? 500} characters. The worked example’s message is filled in; the model’s words
              in reply are its own.</p>
            <Explained id="agents.actor.crash_at">
              {control => <label className="field"><span className="field__label">Crash at</span>
                <select {...control} value={crash} disabled={awake} onChange={event => setCrash(event.target.value as CrashPoint | "")}>
                  <option value="">Do not crash</option>
                  {(actors.data?.crash_points ?? []).map(p => <option key={p} value={p}>{CRASH_WORDS[p]}</option>)}
                </select></label>}
            </Explained>
            <p className="ag-note">The crash point applies to the next wake you start here, by any of its buttons, and only to a turn’s first attempt. The two
              noticeboard points apply to the first <code>post_to_board</code> in that wake.</p>
            <div className="ag-choices">
              <Explained action="agents.actor.leave">
                {control => <button {...control} type="button" className="button" disabled={!!messageBlocked || pending}
                  onClick={() => leave.mutate({ name: selected, text: message, wake: false, crash_at: null })}>Leave it in the mailbox</button>}
              </Explained>
              <Explained action="agents.actor.send">
                {control => <button {...control} type="button" className="button button--primary" disabled={!!messageBlocked || !!wakeBlocked || pending}
                  onClick={() => send.mutate({ name: selected, text: message, wake: true, crash_at: crash || null })}>Send and wake</button>}
              </Explained>
            </div>
            {modelNote && <p className="note" role="note">{modelNote}</p>}
            <ul className="ag-list ag-note">
              <li><strong>Leave it in the mailbox</strong> will write one new file in <code>mailbox/</code> and send nothing. {messageBlocked ?? ""}</li>
              <li><strong>Send and wake</strong> will write the message to the mailbox, ask Ollama which models are installed (to check {view.actor?.model.name}
                {" "}is still the one the agent was made with), then start a new process that reads the files and sends the turn’s model calls to Ollama.{crashText}
                {" "}{messageBlocked ?? wakeBlocked ?? ""}</li>
            </ul>
            <WakeStatus view={view} status={status} said={said} failed={failed?.error ?? null} pending={pending}
              onStop={() => stop.mutate(selected)} onShowTurn={runId => set({ turn: runId, call: null })} />
          </section>

          <section className="ag-panel" aria-labelledby="ag-actor-timers">
            <h2 id="ag-actor-timers">6. Timers</h2>
            <p>The agent sets a <GlossaryTerm term="Timer">timer</GlossaryTerm> itself, with its <code>set_timer</code> tool, when a message asks to be
              reminded: 1, 2, 5, 15 or 60 minutes. It is kept in <code>timers.json</code>, so it is still there after the lab restarts.</p>
            <p className="ag-note">Timers do not wake the agent by themselves here: the lab contacts Ollama only when you press a button. A timer becomes
              due on the server’s clock and waits in <code>timers.json</code> until you deliver it.</p>
            <TimersTable view={view} onElapsed={setElapsed} />
            {view.full.timers && <p className="note">This agent has {limits?.timers ?? 16} timers waiting, the most the lab keeps: its next set_timer is refused.</p>}
            <Explained action="agents.actor.deliver">
              {control => <button {...control} type="button" className="button button--primary" disabled={!dueNow || !!wakeBlocked || pending}
                onClick={() => deliver.mutate({ name: selected, crash_at: crash || null })}>Deliver due timers</button>}
            </Explained>
            <p className="ag-note">{!dueNow ? "No timer is due yet." : wakeBlocked ?? `Will put one mailbox message per due timer, oldest first, record each in deliveries.json, then start a wake as Send and wake does.${crashText}`}</p>
          </section>

          <section className="ag-panel" aria-labelledby="ag-actor-crash">
            <h2 id="ag-actor-crash">7. After a crash, and carrying on</h2>
            {!open && !view.turns.some(t => t.attempt > 1) && <p>Choose a crash point above and wake the agent: its process sends itself SIGKILL there, the
              operating system ends it at once, and the turn is left unfinished in the mailbox. Then wake it again and see which steps the new process replays from
              the journal and which it sends.</p>}
            <UnfinishedTurn view={view} />
            <div className="ag-choices">
              {open && <Explained action="agents.actor.carry_on">
                {control => <button {...control} type="button" className="button button--primary" disabled={!!wakeBlocked || pending}
                  onClick={() => wake.mutate({ name: selected, crash_at: crash || null })}>Wake to carry on</button>}
              </Explained>}
              {!open && waiting > 0 && <Explained action="agents.actor.wake">
                {control => <button {...control} type="button" className="button button--primary" disabled={!!wakeBlocked || pending}
                  onClick={() => wake.mutate({ name: selected, crash_at: crash || null })}>Wake the agent</button>}
              </Explained>}
              {open && !awake && <Explained action="agents.actor.discard">
                {control => <button {...control} type="button" className="button" disabled={pending || view.state === "locked"}
                  onClick={() => discard.mutate(selected)}>Discard the unfinished turn</button>}
              </Explained>}
            </div>
            {(open || waiting > 0) && <p className="ag-note">{wakeBlocked ?? (open
              ? `Wake to carry on will start a new process: turn ${open.turn}’s attempt ${open.attempt + 1} replays every step its journal holds and sends only the rest, then the process handles any other waiting message.${crashText}`
              : `Wake the agent will start a new process to handle the ${waiting} waiting message${waiting === 1 ? "" : "s"}, oldest first, at most ${limits?.messages_per_wake ?? 4}.${crashText}`)}
              {open && !awake ? ` Discard the unfinished turn will mark message ${open.message} discarded, keep every file and send nothing.` : ""}</p>}
            <TurnList view={view} chosen={params.get("turn") ?? undefined} onShow={runId => set({ turn: runId, call: null })} />
            {params.get("turn") && <TurnDetail name={selected} view={view} runId={params.get("turn")!} callN={Number(params.get("call")) || undefined}
              onInspect={n => set({ call: String(n) })} />}
          </section>

          <section className="ag-panel" aria-labelledby="ag-actor-measured">
            <h2 id="ag-actor-measured">8. Measured</h2>
            <p>Each wake is one process’s life. These are its measurements and the totals since the agent was made: how long a process takes to start and to build
              its first request, how much of the agent’s life it was awake, how much of an awake wake the processor was busy, and how many model calls were sent
              rather than replayed. Each figure says whether it was measured, reported by Ollama, worked out from measured values, or is not known.</p>
            <ActorWakes view={view} />
          </section>
        </>}

    <section className="ag-panel" aria-labelledby="ag-actor-recorded">
      <h2 id="ag-actor-recorded" tabIndex={-1}>Recorded on the owner’s Mac</h2>
      <ActorRecorded />
    </section>

    <section className="ag-panel" aria-labelledby="ag-actor-elsewhere">
      <h2 id="ag-actor-elsewhere">9. The same shape elsewhere</h2>
      <ActorElsewhere />
    </section>

    <section className="ag-panel" aria-labelledby="ag-actor-code">
      <h2 id="ag-actor-code">The code that does it</h2>
      <p className="ag-note">A side effect with its key, and one wake handling the mailbox, as they are in <code>server/modellab/agents/actor_turn.py</code>.</p>
      <CodeExcerpt name="actor_turn_effect" />
      <CodeExcerpt name="actor_wake" />
    </section>
  </div>;
}

/** Where the person is in the worked example, read from the agent's files, and the code check once a turn is handled. */
function ExampleProgress({ view, check }: { view: ActorView; check: { passed: boolean; checks: { name: string; passed: boolean; detail: string }[] } | undefined }) {
  const steps: [string, boolean][] = [
    ["Make the agent", true],
    ["Send the message and wake it (the example expects the agent to remember the planting and set a timer)", view.mailbox.some(m => m.kind === "message" && m.status === "handled") && view.timers.length > 0],
    ["Wait for the timer to be due (2 minutes)", view.timers.some(t => t.status !== "waiting")],
    ["Choose “After the line is written, before the journal records it” and deliver the timer", view.wakes.some(w => w.trigger === "timer")],
    ["See the wake end by SIGKILL with the turn unfinished", view.wakes.some(w => w.outcome === "crashed")],
    ["Wake to carry on: the new process replays the journal and writes the board line once", view.turns.some(t => t.attempt > 1 && t.state === "handled")],
    ["The code check passes", !!check?.passed],
  ];
  return <div className="ag-stack">
    <h3>The worked example, step by step</h3>
    <ol className="ag-actor-steps">{steps.map(([label, done]) => <li key={label}>{label}: <strong>{done ? "done" : "not yet"}</strong></li>)}</ol>
    {check && <>
      <p className={`ag-verdict ${check.passed ? "ag-verdict--ok" : "ag-verdict--danger"}`}>{check.passed ? "The example’s code check passes" : "The example’s code check does not pass yet"}</p>
      <ul className="ag-list ag-note">{check.checks.map(c => <li key={c.name}>{c.passed ? "Passed" : "Not passed"}: {c.detail}</li>)}</ul>
      <p className="ag-note">Run by the lab’s code on the files now (<code>GET …/check</code>, the rule in <code>server/modellab/agents/fixtures/actor_example.json</code>). It is written
        for the worked example: on another conversation it does not pass, and that says nothing about the agent.</p>
    </>}
  </div>;
}

/** The wake's state where the buttons are: what was sent, the live turn, Stop, and how the last wake ended. Always drawn, so focus has somewhere to stay. */
function WakeStatus({ view, status, said, failed, pending, onStop, onShowTurn }: {
  view: ActorView; status: RefObject<HTMLDivElement | null>; said: string | null; failed: Error | null; pending: boolean;
  onStop: () => void; onShowTurn: (runId: string) => void;
}) {
  const last = view.wakes.at(-1);
  const awake = view.state === "awake";
  return <div className="ag-live" ref={status} tabIndex={-1} aria-label="The wake">
    {said && <p className="ag-actor-said">{said}</p>}
    {pending && <Loading label="Waiting for the lab’s server" />}
    {failed && <ErrorState error={failed} />}
    {awake ? <>
      <p><strong>Awake: wake {view.held?.wake}{view.held?.pid ? `, process ${view.held.pid}` : ""}.</strong> The page reads the agent’s files once a second
        until it is asleep again.</p>
      {view.open_turn ? <LiveTurn runId={view.open_turn.run_id} /> : <p className="ag-note">The process is starting or reading the mailbox.</p>}
      <Explained action="agents.actor.stop">
        {control => <button {...control} type="button" className="button" disabled={pending} onClick={onStop}>Stop the process now</button>}
      </Explained>
    </> : last ? <>
      <p><strong>Asleep.</strong> The last wake, wake {last.n}: {endedWords(last)}.</p>
      {last.report && last.report.turns.length > 0 && <ul className="ag-list">{last.report.turns.map(t => <li key={`${t.run_id}-${t.attempt}`}>
        Turn {t.turn}, attempt {t.attempt}: {t.state === "handled" ? "handled" : t.state}, {t.sent} model call{t.sent === 1 ? "" : "s"} sent and {t.replayed} replayed
        {" "}<button type="button" className="button button--small" data-no-explain="view" aria-label={`Show turn ${t.turn} step by step`}
          onClick={() => onShowTurn(t.run_id)}>Show</button></li>)}</ul>}
      {last.error && last.outcome === "failed" && <p className="note">{[last.error.message, last.error.hint].filter(Boolean).join(" ")}</p>}
    </> : <p><strong>Asleep, and never woken yet.</strong></p>}
  </div>;
}
