/**
 * Section 2 of An agent that sleeps: who uses an agent like this and why, before any term,
 * and one drawing of what the lab's code does (an illustration, not data) with the same
 * content as a table.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";

// Each line is short enough for its box at the usual text size in the widest common sans-serif (ActorTab.test.tsx).
const BOXES: { x: number; y: number; kind: "files" | "process" | "plain"; title: string; lines: string[] }[] = [
  { x: 10, y: 10, kind: "files", title: "1. The agent’s folder", lines: ["actor.json, memory.json,", "timers.json, mailbox/, …", "Asleep: no process exists"] },
  { x: 255, y: 10, kind: "plain", title: "2. A message or a timer", lines: ["and you press a button:", "Send and wake, Deliver", "due timers or Wake to", "carry on"] },
  { x: 500, y: 10, kind: "process", title: "3. A wake: a new process", lines: ["starts (the cold start)", "and reads every file;", "no memory carries over"] },
  { x: 500, y: 130, kind: "process", title: "4. One message at a time", lines: ["model calls and tools;", "each step written to the", "journal as it finishes"] },
  { x: 255, y: 130, kind: "process", title: "5. Writes back and exits", lines: ["memory, timers, board,", "turns; the lab records", "the wake in wakes.json"] },
];

function Arrow({ d }: { d: string }) {
  return <path className="ag-actor-cycle__edge" d={d} markerEnd="url(#ag-actor-head)" />;
}

export function ActorCycle() {
  return <figure className="ag-figure">
    <figcaption><strong>Asleep, woken, asleep again.</strong> A drawing of what the lab’s code does (an illustration, not measured data).</figcaption>
    <div className="ag-diagram ag-diagram--wide">
      <svg className="ag-actor-cycle" viewBox="0 0 720 300" role="img"
        aria-label="1: the agent is a folder of files and no process. 2: a message or a due timer, and your button press. 3: a new process starts and reads every file. 4: it handles one message at a time, calling the model and tools and journalling each step. 5: it writes everything back and exits, and the agent is asleep again in its folder. Apart from the loop: the model's weights in Ollama, which no wake changes.">
        <defs><marker id="ag-actor-head" viewBox="0 0 10 10" refX={9} refY={5} markerWidth={7} markerHeight={7} orient="auto-start-reverse">
          <path className="ag-actor-cycle__head" d="M 0 0 L 10 5 L 0 10 z" /></marker></defs>
        {BOXES.map(b => <g key={b.title}>
          <rect className={`ag-actor-cycle__box${b.kind === "plain" ? "" : ` ag-actor-cycle__box--${b.kind}`}`} x={b.x} y={b.y} width={210} height={96} rx={4} />
          <text className="ag-actor-cycle__title" x={b.x + 8} y={b.y + 20}>{b.title}</text>
          {b.lines.map((line, i) => <text key={i} className="ag-actor-cycle__text" x={b.x + 8} y={b.y + 40 + i * 15}>{line}</text>)}
        </g>)}
        <Arrow d="M 220 58 H 251" />
        <Arrow d="M 465 58 H 496" />
        <Arrow d="M 605 106 V 126" />
        <Arrow d="M 500 178 H 469" />
        <Arrow d="M 255 178 H 115 V 110" />
        <text className="ag-actor-cycle__text" x={119} y={168}>asleep again</text>
        <rect className="ag-actor-cycle__box ag-actor-cycle__box--fixed" x={10} y={242} width={700} height={52} rx={4} />
        <text className="ag-actor-cycle__title" x={18} y={260}>Not in the loop: the model’s weights, in Ollama</text>
        <text className="ag-actor-cycle__text" x={18} y={275}>A wake only sends chats to Ollama; nothing here changes the model.</text>
        <text className="ag-actor-cycle__text" x={18} y={289}>What the agent learns is text in its files.</text>
      </svg>
    </div>
    <TableScroll label="The drawing as a table">
      <table className="data-table teaching-table ag-table">
        <caption>The same loop as a table: what exists, what a wake changes, and what stays the same</caption>
        <thead><tr><th scope="col">Stage</th><th scope="col">What exists</th><th scope="col">What changes</th><th scope="col">What stays the same</th></tr></thead>
        <tbody>
          <tr><th scope="row">Asleep</th><td>The agent’s folder of files. No process; the lab’s server holds nothing of the agent beyond its files.</td><td>Nothing: a due timer waits for you.</td><td>Every file.</td></tr>
          <tr><th scope="row">A message or a timer</th><td>A new file in <code>mailbox/</code> (a timer becomes one when you deliver it).</td><td>The mailbox gains one file.</td><td>Everything else.</td></tr>
          <tr><th scope="row">The wake starts</th><td>A new process, which reads the files.</td><td><code>wakes.json</code> records that the wake began; its start is measured.</td><td>The files.</td></tr>
          <tr><th scope="row">A turn</th><td>The process, the model in Ollama, the turn’s journal.</td><td>The memory, the timers and the board as the tools write them, the journal step by step, then the conversation and <code>turns.json</code> when the turn ends.</td><td>The model’s weights; finished turns.</td></tr>
          <tr><th scope="row">The process exits</th><td>The folder again, and no process.</td><td>The lab writes the wake’s end and what it measured into <code>wakes.json</code>.</td><td>The model’s weights.</td></tr>
        </tbody>
      </table>
    </TableScroll>
  </figure>;
}

export function ActorIdea() {
  return <>
    <p>A garden helper you message on Monday and that reminds you on Tuesday is not one long run: almost all of the time it is waiting. So is a support
      agent that follows one customer’s case for a week, or a coding agent that waits hours for a review. Each one needs a name to be found by, its own
      stored state, a rule that it handles one thing at a time, a way to wait that holds nothing running, a way to be woken by a message or by a timer it set
      itself, and a way to carry on after the computer running it dies without doing the same thing twice.</p>
    <p>That shape is called an <GlossaryTerm term="Actor">actor</GlossaryTerm>: one named agent with its own state and a{" "}
      <GlossaryTerm term="Mailbox">mailbox</GlossaryTerm>. Here it is built small enough to read. The agent’s whole state is a folder of small files.
      Between messages no process exists for it. Each <GlossaryTerm term="Wake">wake</GlossaryTerm> is a new process on this computer that reads the
      folder, handles the mailbox one message at a time, writes everything back and exits. And you can kill that process part-way, for real, and watch the
      next wake carry on from the turn’s journal.</p>
    <ActorCycle />
  </>;
}
