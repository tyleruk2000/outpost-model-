/**
 * Section 2: the job and the pipeline. The seven labels with the label guide the teacher is
 * sent (the overview's `task.guide`), the three sources of queries, and the training loop the
 * student runs as a flow (the chosen candidate's plan until a student of the person's own is
 * trained). Reads the overview only; contacts nothing.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { TableScroll } from "../../components/TableScroll";
import type { ArmRecord, Overview } from "./distilApi";
import { loopFlow } from "./distilFlow";

export function TheJobSection({ overview, arm }: { overview: Overview; arm: ArmRecord | null }) {
  const task = overview.task;
  const candidate = overview.candidates.find(entry => entry.name === overview.chosen) ?? overview.candidates[0];
  return <div className="dl-stack">
    <p>
      The job: a person types a search query into an offline household emergency library, and something gives its topic, so the search can offer the right shelf.
      A large model can do it. The question is whether a small one, trained on what the large one writes, does it too, and that is measured on this page, not assumed.
    </p>
    <TableScroll label="The seven labels and the label guide">
      <table className="data-table teaching-table">
        <caption>The seven labels and the <GlossaryTerm term="Label guide">label guide</GlossaryTerm>, sent with every labelling call</caption>
        <thead><tr><th scope="col">Label</th><th scope="col">Covers</th></tr></thead>
        <tbody>{task.guide.map(row => <tr key={row.label}><th scope="row">{row.label}</th><td>{row.covers}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p>
      Each training line is a query, then <code>{task.separator}</code>, then its label: <code>boil water notice how long{task.separator}water</code>.
      The student reads characters from a fixed alphabet of {task.alphabet.length} (letters, digits, a space and a few marks), and its answer is the label whose first letter it scores highest after <code>{task.separator}</code>.
    </p>
    <div className="dl-part">
      <h3>Three sources of queries</h3>
      <ul>
        <li><strong>Written by the teacher</strong> (<GlossaryTerm term="Synthetic data">synthetic data</GlossaryTerm>): the set you make in section 4. A tenth is held back as the <GlossaryTerm term="Teacher-written test">teacher-written test</GlossaryTerm>.</li>
        <li><strong>Written for this lesson</strong>: {task.authored.dev} development queries, used to choose settings, and {task.authored.test} test queries, read once at the end. They were written by an AI agent and each label checked by a second one: a different source from the teacher, not people typing into a search box.</li>
        <li><strong>Outside the task</strong>: {task.authored.outside} nonsense strings, general requests and searches the library does not cover, to see what a narrow model does with them.</li>
      </ul>
    </div>
    {candidate && <div className="dl-part">
      <h3>The training loop</h3>
      <p>
        The student is the lab’s own GPT, trained from nothing. Each update draws a batch of lines, scores the next character after <code>{task.separator}</code> and moves the weights towards the teacher’s label (hard labels) or the teacher’s probabilities over the seven labels (soft targets).
        Only that one position counts: the student is not taught to write queries.
      </p>
      <ProcessFlow label={arm ? "One arm of your student, as it trained" : `One arm with the ${candidate.name} setting, before any student is trained here`}
        record={loopFlow(arm, candidate, Number(candidate.settings.batch_size ?? 32))} />
    </div>}
  </div>;
}
