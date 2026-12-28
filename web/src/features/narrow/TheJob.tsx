/**
 * Sections 2 and 3: the job in Outpost's search box, as this repository records it (25 December
 * draft and the design's "Facts about Outpost's search box"), and what the lab had measured on a
 * narrow job before this lesson (the topic task's one read, `distilRecorded.json`, and the sums,
 * `thinking/steps_recorded.json`, both carried into `narrowRecorded.json`'s `before`).
 *
 * Nothing here is run by the lab: the flow is a plan of Outpost's code, labelled as Outpost's.
 */
import { Link } from "react-router";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowRecord } from "../../components/processFlow/types";
import { TableScroll } from "../../components/TableScroll";
import { RECORDED } from "./Recorded";
import { sent } from "./narrowWords";

export const OUTPOST_REVISION = "e72ea925";

/** Outpost's search route as this repository records it: a plan, never run by the lab. */
export function outpostFlow(): FlowRecord {
  return {
    mode: "plan",
    source: `Outpost at ${OUTPOST_REVISION}, as recorded in this repository (the 25 December draft: suggest.ts, query.ts); not run by the lab`,
    nodes: [
      { id: "typed", label: "A person types in the search box", kind: "person", state: "not_started" },
      { id: "words", label: "The text is split into words", kind: "code", state: "not_started" },
      { id: "missing", label: "Is a word of 3 or more letters in fewer than 2 passages?", kind: "check", state: "not_started", fanOut: "one" },
      { id: "offer", label: "“Did you mean” by the rule: the nearest library word", kind: "code", state: "not_started" },
      { id: "results", label: "Results for what was typed", kind: "end", state: "not_started" },
    ],
    edges: [
      { from: "typed", to: "words", taken: null },
      { from: "words", to: "missing", taken: null },
      { from: "missing", to: "offer", label: "yes", taken: null },
      { from: "missing", to: "results", label: "no", taken: null },
      { from: "offer", to: "results", label: "offered, never replaced", taken: null },
    ],
  };
}

const RULE_STEPS: [string, string][] = [
  ["Which word is asked about", "A word of 3 or more letters held by fewer than 2 passages."],
  ["How near a word must be", "At most 2 edits, or 1 for a typed word of 4 letters or fewer; an edit adds, drops or changes a letter, or swaps two side by side."],
  ["Which words may be offered", "Words held by 2 or more passages."],
  ["Which one first", "The nearest; then one with the same first letter; then the commoner; then in alphabetical order."],
  ["What is done with it", "It is offered as “Did you mean”; the search runs on what was typed."],
];

export function TheJobSection() {
  return <div className="nm-stack">
    <p>
      A person in a hurry types “change car vattery” into Outpost’s search box. The word “vattery” is in no passage of the library, so the box offers “Did you mean battery”.
      That is a narrow job: one typed word in, one library word (or nothing) out, and the right answer can be checked.
    </p>
    <p className="nm-warn">These are facts about Outpost as this repository recorded them on 25 December 2026, at revision <code>{OUTPOST_REVISION}</code>. The lab does not run Outpost, and nothing here sends a model to it.</p>
    <ProcessFlow label="Outpost’s search route, as recorded" record={outpostFlow()} />
    <div className="nm-part">
      <h3>The rule, step by step</h3>
      <p>The lab’s copy of the rule (<code>server/modellab/narrow/rule.py</code>) was written from the recorded description, not from Outpost’s code. Its distance is the <GlossaryTerm term="Edit distance">edit distance</GlossaryTerm> that counts a swap of two letters side by side as one edit.</p>
      <TableScroll label="The rule’s steps">
        <table className="data-table teaching-table">
          <caption>The rule’s steps</caption>
          <thead><tr><th scope="col">Step</th><th scope="col">What the rule does</th></tr></thead>
          <tbody>{RULE_STEPS.map(([step, does]) => <tr key={step}><th scope="row">{step}</th><td>{does}</td></tr>)}</tbody>
        </table>
      </TableScroll>
      <p>Outpost’s box waits 140 ms after typing stops before it asks, and keeps no log of searches, so there is no record of real typing to learn from. Its only model runtime runs one encoder, all-MiniLM-L6-v2 at 22,972,370 bytes, from a manifest with no field for a model that writes text.</p>
    </div>
  </div>;
}

const share = (part: number, whole: number) => `${(100 * part / whole).toLocaleString("en-GB", { maximumFractionDigits: 1 })}%`;

export function BeforeSection() {
  const before = RECORDED.before;
  const topic = (id: string) => before.topics[id];
  const sums = (form: string) => before.sums[form]?.map(entry => entry.right).join(", ") ?? "not recorded";
  const rows: [string, string][] = [["The teacher (a large model)", "teacher"], ["The word counter", "word-counts-hard"], ["The keyword rule", "rule"],
    ["The GPT student, seed 0", "gpt-hard-seed-0"], ["The GPT student, seed 1", "gpt-hard-seed-1"], ["The GPT student, seed 2", "gpt-hard-seed-2"]];
  return <div className="nm-stack">
    <p>The lab had already trained a small GPT on two narrow jobs. On one it learned the job; on the other it did not. What differed is what this lesson tests on correction.</p>
    <div className="nm-part">
      <h3>Sorting a query by topic: the GPT did worst</h3>
      <TableScroll label="Right on the 210 authored test queries of the topic task">
        <table className="data-table teaching-table">
          <caption>Right on the 210 authored test queries of the topic task</caption>
          <thead><tr><th scope="col">Model</th><th scope="col">Right</th></tr></thead>
          <tbody>{rows.map(([label, id]) => { const rate = topic(id); return <tr key={id}><th scope="row">{label}</th>
            <td>{rate ? <PassRate right={rate.k} total={rate.n} unit="cases" of="query" interval={sent(rate)} /> : "not recorded"}</td></tr>; })}</tbody>
        </table>
      </TableScroll>
      <p>
        {share(before.unseen.test.unseen, before.unseen.test.words)} of the words in the test queries never occur in the training lines, against {share(before.unseen.held.unseen, before.unseen.held.words)} in the queries held back from the same lines.
        The examples did not cover what the test asked. See <Link to="/distil">Teach a small model</Link>.
      </p>
    </div>
    <div className="nm-part">
      <h3>Sums: the GPT learned the job</h3>
      <p>Right of 200 unseen 2-digit sums after {formatCount(before.sums_steps)} updates, seeds 0, 1 and 2 (recorded {before.sums_recorded_at}): worked steps, then answer, {sums("steps")}; answer only, {sums("direct")}.
        Code made every target, in any number, and the held-back sums were of the same kind as the training ones.</p>
    </div>
    <p>Correction is the second kind of job: code makes every slip and its answer. Whether the slips people type are like the ones code makes is what the authored test asks.</p>
  </div>;
}
