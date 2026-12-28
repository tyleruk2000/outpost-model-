/**
 * One machine: what this lab stored about it, what it last reported and when, its state
 * in words, and Check and Remove.
 *
 * The machine is asked (one `GET .../check`) when the person presses Check, and by the
 * screen while it is open and in view, as `autoCheck.ts` bounds it: once on opening,
 * then every 10 seconds, never two at once. What is shown from an earlier check says
 * when it was heard. A timed check is announced only when the state it finds differs.
 *
 * Everything a machine reported (`reported`, `last_status`) is shown as React text only,
 * each field checked for its type and cut to a length on screen; it is never markup, a
 * link, a class name or a style. A machine's own refusal is a quoted, labelled line.
 *
 * Keyboard: Check keeps its focus while the lab waits (it is marked unavailable, not
 * disabled, and a second press is ignored) and the result is announced. Remove opens the
 * lab's shared deletion preview; Escape or "Keep it" returns focus to Remove, and a
 * confirmed removal is announced by the list, which takes focus.
 */

import { useQueryClient } from "@tanstack/react-query";
import { forwardRef, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount, formatDate } from "../../components/format";
import { checkMachine, type CheckResult, machinesQuery, type MachineView } from "./api";
import { type Limiter, type Outcome, STOPS, useAutomaticChecks } from "./autoCheck";
import { stateWords, type StateWords } from "./fleetWords";

/** Lengths on screen: the server's own limits (`schemas.py`, `machines.py`). */
const NAME = 80;
const VERSION = 80;
const SYSTEM_TEXT = 200;
const WORD = 40;
const LIST = 16;

/** Removed as `fleet/text.py clean_text` removes them: controls (Cc), format characters
 * (Cf: direction overrides and isolates, zero-width characters), lone surrogates (Cs),
 * unassigned code points and noncharacters (Cn), and the line and paragraph separators. */
const REMOVED = /[\p{Cc}\p{Cf}\p{Cs}\p{Cn}\p{Zl}\p{Zp}]/gu;
const MARK = /[\p{Mn}\p{Me}]/u;
const MAX_COMBINING_RUN = 8;

/** A machine's text, if it is text, cleaned as the server cleans it and cut to `limit`
 * characters (code points). The server cleans what it stores; a record changed on disk
 * is not trusted to be clean: a direction override would reorder what follows it. */
export function shown(value: unknown, limit: number): string | null {
  if (typeof value !== "string") return null;
  const kept: string[] = [];
  let marks = 0;
  for (const character of value.replace(REMOVED, "")) {
    if (MARK.test(character)) {
      marks += 1;
      if (marks > MAX_COMBINING_RUN) continue;
    } else {
      marks = 0;
    }
    kept.push(character);
    if (kept.length > limit) break;
  }
  if (kept.length === 0) return null;
  return kept.length > limit ? `${kept.slice(0, limit).join("")}…` : kept.join("");
}

const count = (value: unknown): number | null =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;

function words(value: unknown): string | null {
  if (!Array.isArray(value)) return null;
  const items = value.slice(0, LIST).map(item => shown(item, WORD)).filter((item): item is string => item !== null);
  return items.length === 0 ? null : items.join(", ") + (value.length > LIST ? ", …" : "");
}

/** A time the server gave in seconds since 1970, as a local date and time. */
export function when(seconds: number | null | undefined): string | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return null;
  const date = new Date(seconds * 1000);
  // Past what a date can hold (about 275,000 years from 1970): not a time this lab can show.
  return Number.isNaN(date.getTime()) ? null : formatDate(date.toISOString());
}

const NOT_REPORTED = "Not reported";

function activity(active: unknown): string {
  if (active === null) return "Not training";
  if (typeof active !== "object" || active === undefined) return NOT_REPORTED;
  const run = active as Record<string, unknown>;
  // The one kind a machine trains (`kinds: ["gpt"]`) said as the lab names it elsewhere; any other as reported.
  const kind = run.kind === "gpt" ? "GPT" : shown(run.kind, WORD) ?? "an unnamed kind of";
  const step = count(run.step);
  const total = count(run.total_steps);
  const device = shown(run.device, WORD);
  const progress = step === null ? "" : `: step ${formatCount(step)}${total === null ? "" : ` of ${formatCount(total)}`}`;
  const mine = run.sent_by_you === true ? " (sent by this lab)" : "";
  return `Training a ${kind} run${progress}${device ? ` on ${device}` : ""}${mine}`;
}

/** One fact; `code` for names the machine uses itself (its devices), drawn as code. */
function Fact({ name, children, code = false }: { name: string; children: string | null; code?: boolean }) {
  return <div className="fleet-card__fact"><dt>{name}</dt><dd>{children === null ? NOT_REPORTED : code ? <code>{children}</code> : children}</dd></div>;
}

function StateLine({ words: state, labelled }: { words: StateWords; labelled: string }) {
  return <p className={`fleet-state fleet-state--${state.tone}`}><span className="fleet-state__word">{state.title}</span> {labelled}</p>;
}

interface Props {
  machine: MachineView;
  /** This lab's version and data folder, from `/api/system`. */
  labVersion: string | null;
  dataDir: string | null;
  onRemoved: (name: string) => void;
  /** Shared by every card, so the screen's own checks wait on the lab a few at a time. */
  limiter: Limiter;
}

type Checking = { at: "idle" } | { at: "waiting" } | { at: "done"; result: CheckResult } | { at: "failed"; error: unknown };

export const MachineCard = forwardRef<HTMLHeadingElement, Props>(function MachineCard({ machine, labVersion, dataDir, onRemoved, limiter }, heading) {
  const client = useQueryClient();
  const [checking, setChecking] = useState<Checking>({ at: "idle" });
  const [announcement, setAnnouncement] = useState("");
  // While the removal preview is open no timed check is made: a check rewrites this
  // machine's record, which the preview binds, so it would make Remove refuse.
  const [removing, setRemoving] = useState(false);
  const pending = useRef(false);
  const name = machine.name;
  const headingId = `fleet-machine-${machine.machine}`;

  const shownState = useRef<string | null>(machine.last_state);

  /** Ask the machine once; `byPerson` for a press of Check (always announced). */
  const ask = (byPerson: boolean): Promise<Outcome> => {
    if (pending.current) return Promise.resolve("skipped");
    pending.current = true;
    setChecking({ at: "waiting" });
    if (byPerson) setAnnouncement(`Checking ${shown(name, NAME)}…`);
    return checkMachine(machine.machine).then(
      result => {
        pending.current = false;
        setChecking({ at: "done", result });
        const title = stateWords(result.state, result.detail ?? {}).title.toLowerCase();
        if (byPerson || result.state !== shownState.current) setAnnouncement(`Checked ${shown(name, NAME)}: ${title}.`);
        shownState.current = result.state;
        // What the check stored is now this machine's record.
        client.setQueryData<MachineView[]>(machinesQuery.queryKey, list => list?.map(item => item.machine === result.machine.machine ? result.machine : item));
        return result.state === "reachable" ? "reachable" : STOPS.has(result.state) ? "stop" : "failed";
      },
      (error: unknown) => {
        pending.current = false;
        setChecking({ at: "failed", error });
        if (byPerson || shownState.current !== "lab_failed") setAnnouncement(`Could not check ${shown(name, NAME)}.`);
        shownState.current = "lab_failed";
        // The lab itself refused (or did not answer): nothing a later timed check can mend.
        return "stop";
      },
    );
  };
  const { afterCheck } = useAutomaticChecks({
    check: () => ask(false), limiter, enabled: !machine.damaged && machine.identity_changed === null && !removing,
  });
  const check = () => { void ask(true).then(afterCheck); };

  // The state: from the check just made (with its detail), else what the last one stored.
  const result = checking.at === "done" ? checking.result : null;
  const view = result?.machine ?? machine;
  const stateCode = result?.state ?? view.last_state;
  const detail = result?.detail ?? (view.identity_changed
    ? { pinned: view.machine, answered: view.identity_changed.answered } : {});
  const state = stateCode ? stateWords(stateCode, detail, { machineName: name, dataDir }) : null;
  const failure = checking.at === "failed" ? checking.error : null;
  const failureWords = failure ? stateWords(failure instanceof ApiError ? failure.code : "server_unreachable",
    failure instanceof ApiError ? failure.fields : {},
    { dataDir, serverWords: failure instanceof ApiError ? { message: failure.message, hint: failure.hint }
      : { message: "The lab's server did not answer.", hint: "Check that the lab's server is running, then try again." } }) : null;

  const checkedAt = when(result?.checked_at ?? view.last_checked_at);
  const heardAt = when(view.last_heard_at);
  const reachable = stateCode === "reachable";
  const report = view.reported ?? {};
  const status = view.last_status;
  const statusHeard = when(count(status?.heard_at));
  const versionsDiffer = labVersion !== null && view.lab_version !== null && view.lab_version !== labVersion;

  return (
    <article className="fleet-card" aria-labelledby={headingId}>
      <header className="fleet-card__header">
        <h3 className="fleet-card__name" id={headingId} ref={heading} tabIndex={-1}>{shown(name, NAME)}</h3>
        {view.damaged ? <StateLine words={{ title: "Unreadable", tone: "danger", what: "", next: "" }} labelled="record" />
          : state ? <StateLine words={state} labelled={checkedAt ? `· checked ${checkedAt}` : ""} />
          : <p className="fleet-state fleet-state--warn"><span className="fleet-state__word">Not checked</span> since it was added</p>}
      </header>

      {view.damaged ? (
        <p className="note">The lab could not read this machine's record. Remove it, then add the machine again with its key.</p>
      ) : null}

      {state && !reachable ? (
        <div className={`fleet-card__words fleet-card__words--${state.tone}`}>
          <p>{state.what}</p>
          {state.quote ? (
            <blockquote className="fleet-card__quote">
              {shown(name, NAME)} said: “{shown(state.quote.message, 300) ?? ""}”{shown(state.quote.hint, 300) ? ` and suggested: “${shown(state.quote.hint, 300)}”` : ""}
            </blockquote>
          ) : null}
          <p>{state.next}</p>
          {state.command ? <p><code>{state.command}</code></p> : null}
        </div>
      ) : null}

      {failureWords ? (
        <div className="fleet-card__words fleet-card__words--danger" role="alert">
          <p>{failureWords.what}</p>
          <p>{failureWords.next}</p>
          {failureWords.command ? <p><code>{failureWords.command}</code></p> : null}
        </div>
      ) : null}

      {!view.damaged ? <>
        <dl className="fleet-card__facts">
          <Fact name="Address">{view.address}</Fact>
          <Fact name="Key short id">{view.short_key_id}</Fact>
          <Fact name="Machine identity">{view.machine}</Fact>
          <Fact name="Added">{when(view.added_at)}</Fact>
        </dl>
        {view.short_key_id ? <p className="fleet-card__hint">The short id should match the “Fleet key short id” line in the machine's terminal.</p> : null}
        {versionsDiffer ? (
          <p className="note">
            Lab versions differ: this lab runs {labVersion}, the machine reported {shown(view.lab_version, VERSION)}. Both speak
            the same fleet protocol, so they work together, but their training code may differ.
          </p>
        ) : null}

        {heardAt ? (
          <section className={reachable ? "fleet-card__report" : "fleet-card__report fleet-card__report--stale"} aria-labelledby={`${headingId}-report`}>
            <h4 className="fleet-card__report-title" id={`${headingId}-report`}>
              {reachable ? `Reported by the machine when last heard, at ${heardAt}` : `Last known, from ${heardAt}, as the machine reported it`}
            </h4>
            <dl className="fleet-card__facts">
              <Fact name="It calls itself">{shown(report.name, NAME)}</Fact>
              <Fact name="Operating system">{shown(report.operating_system, SYSTEM_TEXT)}</Fact>
              <Fact name="Lab version">{shown(view.lab_version, VERSION)}</Fact>
              <Fact name="Fleet protocol">{count(view.protocol) === null ? null : String(view.protocol)}</Fact>
              <Fact name="PyTorch">{shown(report.torch_version, VERSION)}</Fact>
              <Fact name="Devices" code>{words(report.devices)}</Fact>
              <Fact name="Memory">{count(report.memory_bytes) === null ? null : formatBytes(report.memory_bytes as number)}</Fact>
              <Fact name="Free disk">{count(report.free_disk_bytes) === null ? null : formatBytes(report.free_disk_bytes as number)}</Fact>
              <Fact name="Room in its queue">{count(report.queue_room) === null ? null : formatCount(report.queue_room as number)}</Fact>
            </dl>
            {status ? <>
              <h5 className="fleet-card__report-title">What it was doing{statusHeard ? `, at ${statusHeard}` : ""}</h5>
              <dl className="fleet-card__facts">
                <Fact name="Now">{activity(status.active)}</Fact>
                <Fact name="Runs waiting">{count(status.queued) === null ? null : formatCount(status.queued as number)}</Fact>
              </dl>
            </> : null}
          </section>
        ) : null}
      </> : null}

      <div className="fleet-card__actions">
        <Explained action="fleet.machine.check">
          {control => <button {...control} type="button" className="button" id={`${headingId}-check`}
            aria-labelledby={`${headingId}-check ${headingId}`} aria-disabled={checking.at === "waiting"} onClick={check}>Check</button>}
        </Explained>
        <ConfirmDeletion title="Remove this machine?" level={4}
          load={serverDeletion("fleet-machine", machine.machine).load}
          confirm={serverDeletion("fleet-machine", machine.machine).confirm}
          describe={() => <p>
            This lab forgets {shown(name, NAME)}: its record and the copy of its fleet key kept here. Nothing on the machine
            changes: its runs, data and key stay there. The copies of runs sent to {shown(name, NAME)} stay here, on Runs, until
            you forget each one.
          </p>}
          keeps={<p>To use it again, add it again with its key.</p>}
          opener={(open, busy) => {
            // Not while a check of this machine is on its way: its answer rewrites the record
            // the preview binds, and Remove would then refuse.
            const waiting = busy || checking.at === "waiting";
            return <Explained action="fleet.machine.remove_ask">
            {control => <button {...control} type="button" className="button" id={`${headingId}-remove`}
              aria-labelledby={`${headingId}-remove ${headingId}`} aria-disabled={waiting} onClick={() => { if (!waiting) open(); }}>Remove</button>}
          </Explained>;
          }}
          deleteButton={(remove, disabled, removing) => <Explained action="fleet.machine.remove">
            {control => <button {...control} type="button" className="button button--danger" aria-disabled={disabled}
              onClick={() => { if (!disabled) remove(); }}>
              {removing ? "Removing…" : "Remove the machine"}
            </button>}
          </Explained>}
          onOpenChange={setRemoving}
          onDeleted={() => onRemoved(name)} />
      </div>
      <p className="visually-hidden" role="status">{announcement}</p>
    </article>
  );
});
