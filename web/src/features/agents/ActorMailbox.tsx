/**
 * The agent's mailbox and timers, as its files say. A waiting timer counts down on this
 * page's own clock from the time the server last read it; nothing is fetched for that,
 * and a timer never wakes the agent by itself.
 */
import { useEffect, useState } from "react";
import { Empty } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatDate, formatNumber } from "../../components/format";
import type { ActorView, Timer } from "./actorApi";
import { messageWords } from "./actorWords";

/** "45 s", "2.5 min": a span of seconds as a person reads it. */
export function span(s: number): string {
  if (s < 90) return `${formatNumber(Math.max(0, s), { digits: s < 10 ? 1 : 0 })} s`;
  if (s < 5400) return `${formatNumber(s / 60, { digits: 1, minDigits: 1 })} min`;
  return `${formatNumber(s / 3600, { digits: 1, minDigits: 1 })} h`;
}

export function MailboxTable({ view }: { view: ActorView }) {
  if (!view.mailbox.length) return <Empty title="The mailbox is empty" hint="Leave a message below, or send one and wake the agent." />;
  const hidden = view.mailbox_total - view.mailbox.length;
  return <TableScroll label="The mailbox">
    <table className="data-table teaching-table ag-table">
      <caption>The mailbox, oldest first: {view.pending.length} waiting of {view.mailbox_total}{hidden > 0 ? ` (the oldest ${hidden} handled ones are not listed)` : ""}</caption>
      <thead><tr><th scope="col">Message</th><th scope="col">Kind</th><th scope="col">Text</th><th scope="col">State</th></tr></thead>
      <tbody>{view.mailbox.map(m => <tr key={m.id}>
        <th scope="row"><code>{m.id}</code></th>
        <td>{m.kind === "timer" ? "A timer it set" : "From you"}</td>
        <td className="ag-wrap">{m.text}</td>
        <td><span className={`ag-verdict ${m.status === "handled" ? "ag-verdict--ok" : m.status === "failed" ? "ag-verdict--danger" : m.status === "open" ? "ag-verdict--warn" : "ag-actor-neutral"}`}>
          {messageWords(m)}</span></td></tr>)}</tbody>
    </table>
  </TableScroll>;
}

function timerWords(t: Timer, elapsed: number): string {
  if (t.status === "delivered") return `Delivered at ${formatDate(t.delivered_at!)}, ${span(t.late_s ?? 0)} after it was due (measured), as message ${t.message}`;
  if (t.status === "due") return `Due for ${span((t.due_for_s ?? 0) + elapsed)}: waiting for you to deliver it`;
  const left = (t.due_in_s ?? 0) - elapsed;
  return left > 0 ? `Waiting: due in ${span(left)}` : "Due now by this page’s clock: read the state again to check";
}

/** Seconds since the state was read, ticking once a second while a timer is waiting or due. */
function useElapsed(view: ActorView): number {
  const [now, setNow] = useState(() => Date.now());
  const [read, setRead] = useState(() => Date.now());
  useEffect(() => { setRead(Date.now()); setNow(Date.now()); }, [view.now]);
  const ticking = view.timers.some(t => t.status !== "delivered");
  useEffect(() => {
    if (!ticking) return;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [ticking]);
  return Math.max(0, (now - read) / 1000);
}

/** True once a waiting timer's due time has passed on this page's clock, so Deliver due timers can be offered (the server checks again). */
export function dueByClock(view: ActorView, elapsed: number): boolean {
  return view.timers.some(t => t.status === "due" || (t.status === "waiting" && (t.due_in_s ?? Infinity) - elapsed <= 0));
}

export function TimersTable({ view, onElapsed }: { view: ActorView; onElapsed?: (seconds: number) => void }) {
  const elapsed = useElapsed(view);
  useEffect(() => { onElapsed?.(elapsed); }, [elapsed, onElapsed]);
  if (!view.timers.length) return <Empty title="No timers set" hint="The agent sets one itself with its set_timer tool when a message asks to be reminded." />;
  return <TableScroll label="The agent’s timers">
    <table className="data-table teaching-table ag-table ag-actor-timers">
      <caption>The agent’s timers, from <code>timers.json</code> and <code>deliveries.json</code>: due times on the server’s clock (UTC), the countdown on this page’s own clock</caption>
      <thead><tr><th scope="col">Note</th><th scope="col">State</th><th scope="col">Set at</th><th scope="col">Due at</th></tr></thead>
      <tbody>{view.timers.map(t => <tr key={t.id}>
        <th scope="row" className="ag-wrap">{t.note} <span className="ag-note">({t.minutes} min, key <code>{t.id}</code>)</span></th>
        <td><span className={`ag-verdict ${t.status === "delivered" ? "ag-verdict--ok" : t.status === "due" ? "ag-verdict--warn" : "ag-actor-neutral"}`}>{timerWords(t, elapsed)}</span></td>
        <td>{formatDate(t.set_at)}</td><td>{formatDate(t.due_at)}</td>
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}
