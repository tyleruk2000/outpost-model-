/**
 * Section 3: is the teacher any good? Check the teacher sends the 70 development queries to the
 * teacher in this computer's Ollama with the labelling call and runs the keyword rule on them
 * (`POST /api/distil/teacher-check`); the record is kept and shown on the next visit. Opening
 * the section contacts nothing. The test split is never part of it.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { pairedCounts, pairedWords } from "../../components/passRateWords";
import { TableScroll } from "../../components/TableScroll";
import { checkTeacher, distilKey, type Overview, type Rate, type TeacherCheck } from "./distilApi";
import { OF } from "./distilWords";
import { Refusal, Status, useFocusOn, when } from "./parts";

const interval = (rate: Rate) => rate.shown && rate.low !== null && rate.high !== null ? { low: rate.low, high: rate.high, method: rate.method } : undefined;
const Shown = ({ rate }: { rate: Rate }) => <PassRate right={rate.k} total={rate.n} unit="cases" of={OF} interval={interval(rate)} />;

export function TeacherCheckSection({ overview }: { overview: Overview }) {
  const client = useQueryClient();
  const check = useMutation({
    mutationFn: checkTeacher,
    onSuccess: record => {
      client.setQueryData([...distilKey, "overview"], (old: Overview | undefined) => old ? { ...old, teacher_check: record } : old);
      void client.invalidateQueries({ queryKey: distilKey });
    },
  });
  const record = check.data ?? overview.teacher_check;
  const focus = useFocusOn(check.data ?? check.error);
  const busy = overview.busy.teacher ?? (overview.busy.set ? "A synthetic set is being written" : null);
  return <div className="dl-stack">
    <p>
      Distilling a teacher that is no better than a rule teaches the student nothing but the teacher’s mistakes.
      So the teacher and the <GlossaryTerm term="Keyword rule">keyword rule</GlossaryTerm> are first scored on the {overview.task.authored.dev} development queries, paired on the same queries.
      The test queries are not used here.
    </p>
    <Explained action="distil.teacher.check">
      {control => <button type="button" className="button" {...control} disabled={check.isPending}
        onClick={() => check.mutate()}>{check.isPending ? "Checking the teacher…" : "Check the teacher"}</button>}
    </Explained>
    {check.isPending && <Status>Sending {overview.task.authored.dev} development queries to {overview.plan_defaults.model} in this computer’s Ollama, one at a time.</Status>}
    {busy && !check.isPending && <p className="dl-caption">Going now in this lesson: {busy}. A check now is refused until it ends.</p>}
    {check.error && <Refusal ref={focus} error={check.error} what="Checking the teacher" />}
    {record ? <CheckRecord record={record} focusRef={check.data ? focus : undefined} /> : !check.isPending && <p className="dl-caption">The teacher has not been checked in this lab yet. Opening this section sent nothing.</p>}
  </div>;
}

function CheckRecord({ record, focusRef }: { record: TeacherCheck; focusRef?: React.Ref<HTMLDivElement> | undefined }) {
  const names = { a: "the teacher", b: "the keyword rule", unit: "cases" as const, of: OF };
  const wrong = record.rows.filter(row => !row.teacher_right);
  return <div className="dl-stack">
    <Status ref={focusRef}>
      <span>Checked {when(record.saved)} with {record.model}{record.conditions.teacher_before?.version ? ` (Ollama ${record.conditions.teacher_before.version})` : ""}.</span>
    </Status>
    <ul>
      <li>The teacher: <Shown rate={record.teacher} />.</li>
      <li>The keyword rule: <Shown rate={record.rule} />.</li>
      <li>{pairedCounts(record.paired, names)} {pairedWords(record.paired.verdict, names)}</li>
    </ul>
    {record.gate.passed
      ? <p>This passes the lesson’s check: the paired comparison above puts the teacher ahead of the rule on these queries.</p>
      : <p className="dl-warn">The teacher is not better than a keyword rule on this task here; a student would learn its mistakes. You can still go on.</p>}
    <p className="dl-caption">
      {record.readout.unreadable === 0 ? "Every reply could be read." : `${record.readout.unreadable} replies could not be read and count as wrong.`}
      {" "}Ollama reported a median of {record.timing.ollama_ms ? `${Math.round(record.timing.ollama_ms.median)} ms` : "no time"} a query; the lab’s clock read {record.timing.lab_ms ? `${Math.round(record.timing.lab_ms.median)} ms` : "no time"}.
      {record.conditions.load_before ? ` Load average ${record.conditions.load_before[0]?.toFixed(1)} before${record.conditions.cpu_count ? ` on ${record.conditions.cpu_count} cores` : ""}.` : ""}
    </p>
    <TableScroll label="Right per label on the development queries">
      <table className="data-table teaching-table">
        <caption>Right per label, of 10 development queries each</caption>
        <thead><tr><th scope="col">Label</th><th scope="col">Teacher</th><th scope="col">Keyword rule</th></tr></thead>
        <tbody>{Object.entries(record.per_label).map(([label, value]) => <tr key={label}>
          <th scope="row">{label}</th><td className="dl-num">{value.teacher.k} of {value.teacher.n}</td><td className="dl-num">{value.rule.k} of {value.rule.n}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <details className="dl-details">
      <summary>The {formatCount(wrong.length)} development queries the teacher got wrong, and one exact prompt</summary>
      <div className="dl-stack">
        {wrong.length > 0 ? <TableScroll label="Development queries the teacher got wrong">
          <table className="data-table teaching-table">
            <caption>Development queries the teacher got wrong</caption>
            <thead><tr><th scope="col">Query</th><th scope="col">Its label</th><th scope="col">Teacher said</th><th scope="col">Rule said</th></tr></thead>
            <tbody>{wrong.map(row => <tr key={row.id}><td>{row.query}</td><td>{row.label}</td><td>{row.teacher ?? "could not be read"}</td><td>{row.rule}</td></tr>)}</tbody>
          </table>
        </TableScroll> : <p>None.</p>}
        <pre className="dl-quote">{record.prompt_example}</pre>
      </div>
    </details>
  </div>;
}
