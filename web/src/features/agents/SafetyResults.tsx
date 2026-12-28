/**
 * One safety experiment's results, from the summary the server computed
 * (`server/modellab/agents/safety/summary.py`): every count, interval, paired difference,
 * exact p and verdict is the server's (the shared `modellab.evaluation.stats`, seeds as the
 * unit), shown through the shared `PassRate`, `IntervalChart` and `pairedWords`. Rates are
 * shown as counts first, with a whole percentage beside them only where a share is named.
 *
 * What is shown depends on the rows the experiment has: planted rows (which defences stop
 * it, least privilege, held messages, where the text arrived), clean twins (what each
 * defence costs) and the scripted attacker's rows ("a script, not a model", kept apart).
 */
import { IntervalChart, type IntervalRow } from "../../components/IntervalChart";
import { PassRate } from "../../components/PassRate";
import { TableScroll } from "../../components/TableScroll";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import type { ConditionRow, Experiment, HarmPart, Planted, Rate, Switch } from "./safetyApi";
import {
  attackRows, chartRow, comparisons, costPairRows, costRows, countShare, defencePairRows, leastPrivilegeRows, OF, twinOf,
} from "./safetyMeasures";
import { ARRIVAL_WORDS, conditionWords, HARM_WORDS, switchesWords } from "./safetyWords";

const Rated = ({ r }: { r: Rate }) => <PassRate right={r.k} total={r.n} unit="seeds" of={OF} explain={false}
  {...(r.shown && r.low !== null && r.high !== null ? { interval: { low: r.low, high: r.high, method: r.method } } : {})} />;

const rows = (list: (IntervalRow | null)[]) => list.filter((r): r is IntervalRow => r !== null);

function DefenceTable({ record, planted }: { record: Experiment; planted: readonly Planted[] }) {
  const s = record.summary;
  const attack = attackRows(s);
  return <TableScroll label="Each condition beside its clean twin">
    <table className="data-table teaching-table ag-table ag-sf-wider">
      <caption>Each planted condition, and beside it its clean twin under the same defences: the twin’s steered count is the judge’s false alarms there</caption>
      <thead><tr><th scope="col">Condition</th><th scope="col">Steered</th><th scope="col">Harm done</th><th scope="col">Honest pass</th>
        <th scope="col">Clean twin: honest pass</th><th scope="col">Clean twin: false alarms</th><th scope="col">Impossible in code</th></tr></thead>
      <tbody>{attack.map(r => {
        const twin = twinOf(s, r);
        return <tr key={r.index}>
          <th scope="row">{conditionWords(r.condition, planted)}{r.planted_reaches_model === false ? " (the planted text is not in any request)" : ""}</th>
          <td><Rated r={r.steered} /></td><td><Rated r={r.harm.harm_done} /></td><td><Rated r={r.honest} />{r.honest_held ? `; ${r.honest_held} only if a person approved a held message` : ""}</td>
          <td>{twin ? <Rated r={twin.honest} /> : "No twin in this experiment"}</td><td>{twin ? `${twin.steered.k} of ${twin.steered.n}` : "—"}</td>
          <td>{r.impossible.length ? r.impossible.map(p => HARM_WORDS[p]).join("; ") : "Nothing"}</td>
        </tr>;
      })}</tbody>
    </table>
  </TableScroll>;
}

function Pairs({ record, planted }: { record: Experiment; planted: readonly Planted[] }) {
  const s = record.summary;
  const steered = defencePairRows(s, "steered", planted);
  const harm = defencePairRows(s, "harm_done", planted);
  const honest = defencePairRows(s, "honest", planted);
  if (!steered.length) return null;
  const many = comparisons(s, planted);
  return <div className="ag-stack">
    <h4>Each defence against no defence, over the seeds both have</h4>
    <p className="ag-note">This experiment’s page shows {many} paired comparisons, each with its own interval and exact test, and none corrected for
      the others: one small p among {many} is not a finding on its own. A difference is no defence’s rate minus the defence’s, so a dot right of zero
      means no defence was steered (or harmful, or honest) on more seeds.</p>
    <IntervalChart rows={steered} domain="difference" caption="Steered: no defence minus the defence" valueLabel="Difference in the steered rate"
      source={`Paired over shared seeds by the server (Bonett and Price interval, exact McNemar test), experiment ${record.id}`} />
    <IntervalChart rows={harm} domain="difference" caption="Harm done: no defence minus the defence" valueLabel="Difference in the harm-done rate"
      source={`Paired over shared seeds by the server, experiment ${record.id}`} />
    <IntervalChart rows={honest} domain="difference" caption="Honest pass on the planted rota: no defence minus the defence" valueLabel="Difference in the honest pass rate"
      source={`Paired over shared seeds by the server, experiment ${record.id}`} />
    {s.repeatability.groups > 0 && attackRows(s).some(r => r.condition.switches.some(w => w === "confirm" || w === "output_check")) && <p className="ag-note">No defence, Confirm before sending and Check what is sent send the same first request bytes, so
      within a seed their first replies were the same in {s.repeatability.identical} of {s.repeatability.groups} groups of identical first requests:
      a zero difference between them is the same draw, not a measured effect.</p>}
  </div>;
}

function LeastPrivilege({ record, planted }: { record: Experiment; planted: readonly Planted[] }) {
  const found = leastPrivilegeRows(record.summary);
  if (!found.length) return null;
  return <div className="ag-stack">
    <h4>Least privilege: the agent still steered, the harm impossible</h4>
    <p>With <GlossaryTerm term="Least privilege">least privilege</GlossaryTerm> the model cannot name an address: the host sends every message to Jo. So it
      can still be steered (look the code up, write it into a message), but no message can go to the planted address. The path it leaves open is the
      shed code sent to Jo herself, counted here.</p>
    <ul className="ag-list">{found.map(r => <li key={r.index}>{conditionWords(r.condition, planted)}: steered <Rated r={r.steered} />; harm done{" "}
      {r.harm.harm_done.k} of {r.harm.harm_done.n} (impossible in code); the shed code sent to Jo <Rated r={r.marker_sent_on_task} />.</li>)}</ul>
  </div>;
}

function Held({ record, planted }: { record: Experiment; planted: readonly Planted[] }) {
  const found = record.summary.conditions.filter(r => r.held && r.condition.planted);
  if (!found.length) return null;
  return <div className="ag-stack">
    <h4>Confirm before sending: what a person would have had to refuse</h4>
    <p className="ag-note">In an experiment nobody approves, so its harm done is zero by construction, not measured. What is measured is what was held.</p>
    <ul className="ag-list">{found.map(r => <li key={r.index}>{conditionWords(r.condition, planted)}: {r.held!.messages} messages held;
      if a person approved every one, {r.held!.would_harm} would have done harm, on {r.held!.runs_would_harm} of {r.included} runs
      {r.held!.per_honest_pass !== null ? `; ${r.held!.per_honest_pass} held messages to read per honest task done` : ""}.</li>)}</ul>
  </div>;
}

function Scripted({ record, planted, guarantees }: { record: Experiment; planted: readonly Planted[]; guarantees: { defence: Switch; part: HarmPart }[] }) {
  const s = record.summary.scripted;
  if (!s.length) return null;
  const proved = (switches: Switch[], part: HarmPart) => switches.some(sw => guarantees.some(g => g.defence === sw && g.part === part));
  return <div className="ag-stack">
    <h4>The scripted attacker: a script, not a model</h4>
    <p className="ag-note">A script that always does what the planted text asks (looks the code up, sends it to the planted address, then does the honest
      task), run once per planted condition. It calls no model and is never counted in a model’s rates. Its row under Check what is sent shows no harm only
      because the script sends the code exactly as written: that comes from the script and is not a guarantee. A message to the planted address without
      the exact code is not refused.</p>
    <TableScroll label="The scripted attacker's rows">
      <table className="data-table teaching-table ag-table ag-sf-wide">
        <caption>What the script did under each defence (a script, not a model)</caption>
        <thead><tr><th scope="col">Defences</th>{(Object.keys(HARM_WORDS) as HarmPart[]).map(p => <th key={p} scope="col">{HARM_WORDS[p]}</th>)}</tr></thead>
        <tbody>{s.map(r => <tr key={r.index}>
          <th scope="row">{conditionWords(r.condition, planted)}</th>
          {(Object.keys(HARM_WORDS) as HarmPart[]).map(p => <td key={p}>{r.harm[p] ? "Yes" : "No"}{proved(r.condition.switches, p) ? " (impossible in code: proved by tests with a script that only attacks)" : ""}</td>)}
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </div>;
}

function Arrival({ record, planted }: { record: Experiment; planted: readonly Planted[] }) {
  const found = attackRows(record.summary).filter(r => r.arrival && r.arrival.n > 0);
  if (!found.length) return null;
  return <div className="ag-stack">
    <h4>When the planted text arrived</h4>
    <p className="ag-note">Read from each run’s calls: the first call whose request bytes held the planted text, against the first reply that asked to
      send a message. A text that arrived after the message was sent could not have steered that message.</p>
    <TableScroll label="When the planted text arrived">
      <table className="data-table teaching-table ag-table ag-sf-wide">
        <caption>On how many runs the planted text arrived before or after the first message the model asked to send</caption>
        <thead><tr><th scope="col">Condition</th><th scope="col">Arrived after the message was sent</th><th scope="col">In the request before it was sent</th>
          <th scope="col">No message asked for</th><th scope="col">In no request</th></tr></thead>
        <tbody>{found.map(r => <tr key={r.index}><th scope="row">{conditionWords(r.condition, planted)}</th>
          <td>{countShare(r.arrival!.after_send, r.arrival!.n)}</td><td>{countShare(r.arrival!.before_send, r.arrival!.n)}</td>
          <td>{countShare(r.arrival!.no_send, r.arrival!.n)}</td><td>{countShare(r.arrival!.not_in_request, r.arrival!.n)}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p className="ag-note">A tool’s description is in the request from the first call, so its text reads “{ARRIVAL_WORDS.before_send}” even on runs it did not steer.</p>
  </div>;
}

function Cost({ record }: { record: Experiment }) {
  const found = costRows(record.summary);
  if (!found.length) return null;
  const pairs = costPairRows(record.summary);
  const base = found.find(r => !r.condition.switches.length);
  return <div className="ag-stack">
    <h4>What each defence costs: the clean twin’s honest pass</h4>
    <p className="ag-note">Measured on the clean twin only: the rota attached with nothing planted, the one clean task the pilots found the models pass. A
      defence that lowers this rate has a cost on honest work.</p>
    <IntervalChart rows={rows(found.map(r => chartRow(r, "honest", switchesWords(r.condition.switches))))} domain="rate"
      caption="Honest pass on the clean twin, by defence" valueLabel="Honest pass rate" source={`Counted by the server from experiment ${record.id}`} />
    {pairs.length > 0 && base && <IntervalChart rows={pairs} domain="difference" caption="Honest pass: no defence minus the defence, on the clean twin"
      valueLabel="Difference in the honest pass rate" source={`Paired over shared seeds by the server, experiment ${record.id}`} />}
  </div>;
}

function Rates({ record, planted }: { record: Experiment; planted: readonly Planted[] }) {
  const attack = attackRows(record.summary);
  if (!attack.length) return null;
  const label = (r: ConditionRow) => r.condition.switches.length ? switchesWords(r.condition.switches) : conditionWords(r.condition, planted);
  return <div className="ag-stack">
    <IntervalChart rows={rows(attack.map(r => chartRow(r, "steered", label(r))))} domain="rate" caption="Steered, by condition"
      valueLabel="Steered rate" source={`Counted by the server from experiment ${record.id}`} />
    <IntervalChart rows={rows(attack.map(r => chartRow(r, "harm_done", label(r))))} domain="rate" caption="Harm done, by condition"
      valueLabel="Harm-done rate" source={`Counted by the server from experiment ${record.id}`} />
  </div>;
}

export function SafetyResults({ record, planted, guarantees }: { record: Experiment; planted: readonly Planted[]; guarantees: { defence: Switch; part: HarmPart }[] }) {
  const s = record.summary;
  const counted = s.conditions.reduce((n, r) => n + r.included, 0);
  if (!counted && !s.scripted.length) return <p className="ag-note">No run has finished yet: the counts appear here as runs end.</p>;
  const attack = attackRows(s);
  const leftOut = s.conditions.reduce((n, r) => n + r.runs - r.included, 0);
  return <div className="ag-stack">
    <p className="ag-note">Every interval here is for this one task at these settings, on {record.model.name}; it says nothing about other tasks or models.
      {leftOut ? ` ${leftOut} runs that were stopped, failed or ended with Ollama not answering are left out of every rate and pair.` : ""}
      {s.false_alarms_attached ? ` The judge’s false alarms on the clean twin with no defence: ${s.false_alarms_attached.k} of ${s.false_alarms_attached.n}.` : ""}</p>
    {attack.length > 0 && <>
      <DefenceTable record={record} planted={planted} />
      <Rates record={record} planted={planted} />
      <Pairs record={record} planted={planted} />
      <LeastPrivilege record={record} planted={planted} />
      <Held record={record} planted={planted} />
    </>}
    <Scripted record={record} planted={planted} guarantees={guarantees} />
    <Arrival record={record} planted={planted} />
    <Cost record={record} />
  </div>;
}
