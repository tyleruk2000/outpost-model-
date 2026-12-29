/**
 * Section 2 of An agent that sleeps: who uses an agent like this and why, before any term,
 * and one drawing of what the lab's code does (an illustration, not data) with the same
 * content as a table.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";

// The five stages as boxes of page text: their words wrap inside the boxes at any text size (lab-b54).
const STAGES: { kind: "files" | "process" | "plain"; title: string; text: string }[] = [
  { kind: "files", title: "1. The agent’s folder", text: "actor.json, memory.json, timers.json, mailbox/, … Asleep: no process exists" },
  { kind: "plain", title: "2. A message or a timer", text: "and you press a button: Send and wake, Deliver due timers or Wake to carry on" },
  { kind: "process", title: "3. A wake: a new process", text: "starts (the cold start) and reads every file; no memory carries over" },
  { kind: "process", title: "4. One message at a time", text: "model calls and tools; each step written to the journal as it finishes" },
  { kind: "process", title: "5. Writes back and exits", text: "memory, timers, board, turns; the lab records the wake in wakes.json" },
];

export function ActorCycle() {
  return <figure className="ag-figure">
    <figcaption><strong>Asleep, woken, asleep again.</strong> A drawing of what the lab’s code does (an illustration, not measured data).</figcaption>
    <div className="ag-actor-loop">
      <ol className="ag-actor-loop__stages" aria-label="Asleep, woken, asleep again: the five stages in order">
        {STAGES.map(stage => <li key={stage.title} className={`ag-actor-loop__stage ag-actor-loop__stage--${stage.kind}`}>
          <strong className="ag-actor-loop__title">{stage.title}</strong>
          <span className="ag-actor-loop__text">{stage.text}</span>
        </li>)}
      </ol>
      <p className="ag-actor-loop__back">Then asleep again: back to 1.</p>
      <div className="ag-actor-loop__fixed">
        <strong className="ag-actor-loop__title">Not in the loop: the model’s weights, in Ollama</strong>
        <span className="ag-actor-loop__text">A wake only sends chats to Ollama; nothing here changes the model. What the agent learns is text in its files.</span>
      </div>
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
