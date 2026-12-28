/**
 * Train → Run elsewhere, part 3: Export (local), lab-4gh.10 phase 2. What an export writes,
 * whether any saved adapter can be exported, and every saved export with its checks, its
 * two files' sizes and SHA-256 and its round trip. Export is offered only beside a saved
 * adapter whose recipe meets every stated rule (the design: "For an ineligible adapter the
 * button is absent and the reason is shown instead"); no adapter the lab trains does today.
 * Nothing here connects out.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  type ByHand, type ExportCheck, type ExportReport, type RemoteRunAdapters, type RemoteRunExports, type Rules, type SavedAdapter,
  exportReadBackQuery, longDate, remoteRunExportsQuery, remoteRunJourneyQuery, startExport,
} from "./api";

const OUTCOMES: Record<ExportCheck["outcome"], string> = {
  pass: "Meets the rule",
  fail: "Does not meet the rule",
  not_stated: "Not stated by Cloudflare",
  not_worked_out: "Not worked out",
  not_checked: "Not checked",
};

function number(value: number | undefined): string {
  return value === undefined ? "not measured" : value.toPrecision(3);
}

function CheckTable({ label, checks }: { label: string; checks: ExportCheck[] }) {
  return <TableScroll label={label}>
    <table className="data-table">
      <caption className="visually-hidden">{label}</caption>
      <thead><tr><th scope="col">Check</th><th scope="col">Outcome</th><th scope="col">This export</th><th scope="col">Rule</th></tr></thead>
      <tbody>
        {checks.map(check => <tr key={check.id}>
          <th scope="row">{check.label}</th>
          <td><span className="run-elsewhere__outcome" data-outcome={check.outcome}>{OUTCOMES[check.outcome]}</span></td>
          <td>{check.value}</td>
          <td>{check.rule}</td>
        </tr>)}
      </tbody>
    </table>
  </TableScroll>;
}

function whenMade(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short", timeZone: "UTC" }) + " UTC";
}

/** File names as code, separated by commas. */
function Names({ names }: { names: string[] }) {
  return <>{names.map((name, index) => <span key={name}>{index ? ", " : ""}<code>{name}</code></span>)}</>;
}

/** Whether the export's two files still have the size and SHA-256 its report recorded, read back now. */
function ReadBack({ id }: { id: string }) {
  const query = useQuery(exportReadBackQuery(id));
  if (query.isPending) return <Loading label="Reading the files back" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  const { intact, changed, extra } = query.data;
  return <p className={intact ? undefined : "run-elsewhere__band"} role="status">
    {intact ? "Read back now: both files still have the size and SHA-256 recorded when they were written."
      : <>Read back now: {changed.length ? <><Names names={changed} /> no longer {changed.length === 1 ? "has" : "have"} the recorded size and SHA-256. </> : null}
        {extra.length ? <>The folder also holds <Names names={extra} />. </> : null}
        This export can no longer be planned or deployed; make a new one.</>}
  </p>;
}

/** The commands a person could run by hand instead of Deploy: Cloudflare's own examples, filled in. */
function UploadByHand({ shown, rules, title }: { shown: ByHand; rules: Rules; title: string }) {
  const quote = (id: string) => rules.facts.find(fact => fact.id === id)?.quote ?? "";
  const cited = [...shown.facts, ...shown.groups.flatMap(group => [...group.facts, ...group.commands.flatMap(command => command.facts)])];
  const pages = [...new Set(cited.map(id => rules.facts.find(fact => fact.id === id)?.page))]
    .flatMap(id => id && rules.pages[id] ? [rules.pages[id]] : []);
  return <details className="run-elsewhere__by-hand">
    <summary>Upload by hand instead</summary>
    <p>
      The same upload as Deploy, as commands to run yourself: Cloudflare's own examples, with this export's model{" "}
      <code>{shown.model_id}</code> and fine-tune name <code>{shown.finetune_name}</code> put in.
    </p>
    <ul className="run-elsewhere__notes">{shown.notes.map(note => <li key={note}>{note}</li>)}</ul>
    <p>What it costs and needs, as Cloudflare's pages said:</p>
    {shown.facts.map(id => <blockquote key={id} className="run-elsewhere__quote">{quote(id)}</blockquote>)}
    {shown.groups.map(group => <div key={group.tool} className="run-elsewhere__tool">
      <h4>{group.title}</h4>
      {group.facts.map(id => <blockquote key={id} className="run-elsewhere__quote">{quote(id)}</blockquote>)}
      <ol className="run-elsewhere__commands" aria-label={`${group.title}: commands for ${title}`}>
        {group.commands.map(command => <li key={command.does}>
          <p>{command.does}</p>
          <pre className="run-elsewhere__code" tabIndex={0} aria-label={`${group.title}: ${command.does}`}>{command.text}</pre>
        </li>)}
      </ol>
    </div>)}
    <p className="run-elsewhere__cite">
      From {pages.map((page, index) => <span key={page.address}>{index ? "; " : ""}{page.title}, <code>{page.address}</code></span>)},
      read {longDate(rules.read)}.
    </p>
  </details>;
}

function ExportCard({ report, rules }: { report: ExportReport; rules: Rules }) {
  const trip = report.round_trip;
  const source = report.source;
  const title = `${source.name ?? source.kind} ${source.id}${source.step === null ? "" : `, step ${source.step}`}`;
  return <li className="run-elsewhere__export">
    <h3>{title}</h3>
    <p>Exported {whenMade(report.created_at)} for <code>{report.base.model_id}</code>, against the rules recorded on {longDate(report.rules.read)}. Nothing was sent anywhere.</p>
    <TableScroll label={`Files of ${title}`}>
      <table className="data-table">
        <caption className="visually-hidden">Files of {title}</caption>
        <thead><tr><th scope="col">File</th><th scope="col">Size</th><th scope="col">SHA-256</th></tr></thead>
        <tbody>
          {report.files.map(file => <tr key={file.name}>
            <th scope="row"><code>{file.name}</code></th>
            <td><span className="num">{formatCount(file.bytes)}</span> bytes</td>
            <td><code>{file.sha256}</code></td>
          </tr>)}
        </tbody>
      </table>
    </TableScroll>
    <p>In the lab's data folder at <code>{report.folder}</code>, to copy for an upload by hand. When it was written, the folder held these two files and nothing else.</p>
    <ReadBack id={report.id} />
    <p className="run-elsewhere__band">Not verified against Cloudflare: {report.format.unverified}</p>
    <div className="run-elsewhere__trip">
      <h4><GlossaryTerm term="Round trip">Round trip</GlossaryTerm>: {trip.holds ? "holds" : "does not hold"}</h4>
      {trip.not_run ? <p>{trip.not_run}</p> : <>
        <p>{trip.method}</p>
        <p>
          Largest difference measured: <span className="num">{number(trip.largest_difference)}</span>, against a largest
          change of <span className="num">{number(trip.largest_change)}</span>. Tolerance, worked out for each output: up
          to <span className="num">{number(trip.largest_bound)}</span>. {trip.tolerance}
        </p>
        <p>{trip.not_shown}</p>
      </>}
      <p>Whole model: {report.whole_model_round_trip.run ? "run" : "not run"}. {report.whole_model_round_trip.why}</p>
    </div>
    <details>
      <summary>Every check ({report.checks_before.length + report.checks_after.length})</summary>
      <h4>Before writing</h4>
      <CheckTable label={`Checks before writing ${title}`} checks={report.checks_before} />
      <h4>After writing, from the files read back</h4>
      <CheckTable label={`Checks after writing ${title}`} checks={report.checks_after} />
    </details>
    <details>
      <summary><code>adapter_config.json</code> in full</summary>
      <pre className="run-elsewhere__code">{JSON.stringify(report.config, null, 2)}</pre>
    </details>
    {report.by_hand ? <UploadByHand shown={report.by_hand} rules={rules} title={title} /> : null}
    <details>
      <summary>The {report.tensors.length} tensors</summary>
      <ul className="run-elsewhere__tensors">
        {report.tensors.map(tensor => <li key={tensor.name}><code>{tensor.name}</code> {tensor.dtype} [{tensor.shape.join(", ")}]</li>)}
      </ul>
    </details>
  </li>;
}

function ExportButton({ source, item }: { source: string; item: SavedAdapter }) {
  const client = useQueryClient();
  const step = item.steps.length ? Math.max(...item.steps) : null;
  const run = useMutation({
    mutationFn: () => startExport({ source, id: item.id, step }),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: remoteRunExportsQuery.queryKey });
      // The path's export and check boxes say whether this lab holds an export.
      void client.invalidateQueries({ queryKey: remoteRunJourneyQuery.queryKey });
    },
  });
  const checks = run.error instanceof ApiError && Array.isArray(run.error.fields["checks"])
    ? run.error.fields["checks"] as ExportCheck[] : null;
  return <div className="run-elsewhere__offer">
    <p><code>{item.id}</code>{step === null ? "" : `, saved step ${step}`}</p>
    <Explained action="remoteRun.export.start">
      {control => <button type="button" className="button" {...control} disabled={run.isPending} onClick={() => run.mutate()}>Export for Workers AI</button>}
    </Explained>
    {run.isPending ? <Loading label="Writing and checking the export" /> : null}
    {run.isError ? <ErrorState error={run.error} /> : null}
    {checks ? <CheckTable label={`Checks of ${item.id}`} checks={checks} /> : null}
    {run.isSuccess ? <p role="status">Exported. Its checks and files are listed under Saved exports.</p> : null}
  </div>;
}

function Format({ format }: { format: RemoteRunExports["format"] }) {
  return <div className="run-elsewhere__path">
    <h3>What an export writes</h3>
    <ul className="run-elsewhere__notes">
      <li>Exactly two files, named as Cloudflare's page requires: {format.file_names.map((name, index) =>
        <span key={name}>{index ? " and " : ""}<code>{name}</code></span>)}, in <code>{format.folder}</code> in the lab's data folder.</li>
      <li>The adapter's numbers in <GlossaryTerm term="F16">float16</GlossaryTerm>, half the size of the float32 the lab trains in,
        in a <GlossaryTerm term="Safetensors">safetensors</GlossaryTerm> file.</li>
      <li>Each <GlossaryTerm term="Tensor">tensor</GlossaryTerm> named as <GlossaryTerm term="PEFT">PEFT</GlossaryTerm> names
        it in its own adapter files: <code>{format.naming}</code>.</li>
    </ul>
    <p className="run-elsewhere__band">Not verified against Cloudflare: {format.unverified}</p>
  </div>;
}

function eligibleAdapters(data: RemoteRunAdapters): { source: string; item: SavedAdapter }[] {
  return data.saved.flatMap(source => source.adapters
    .filter(item => item.assessment.verdict === "can_export")
    .map(item => ({ source: source.id, item })));
}

export function ExportSection({ data }: { data: RemoteRunAdapters }) {
  const query = useQuery(remoteRunExportsQuery);
  const shown = eligibleAdapters(data);
  return <section className="run-elsewhere__section" aria-labelledby="run-elsewhere-export">
    <h2 id="run-elsewhere-export">Export (local)</h2>
    <p>
      An export turns one saved adapter into the files Workers AI asks for, checks them against the recorded rules before writing,
      then reads them back and checks them again, including a <GlossaryTerm term="Round trip">round trip</GlossaryTerm>.
      It is written in this lab's data folder and sent nowhere.
    </p>
    <p>
      An export holds the adapter's numbers, which were learnt from the text it was trained on (for an own chat examples adapter,
      your own examples): whoever has the files has what the adapter learnt from that text.
    </p>
    {shown.length === 0
      ? <p className="run-elsewhere__band">
          No saved adapter can be exported yet, so no Export button is offered: an export is offered only for a saved adapter that
          meets every stated rule, and of the kinds the lab trains only a Mistral adapter would. Train one with the commands in
          Mistral 7B on this computer, above.
        </p>
      : <div className="run-elsewhere__offers">
          <h3>Can be exported</h3>
          {shown.map(({ source, item }) => <ExportButton key={`${source}/${item.id}`} source={source} item={item} />)}
        </div>}
    {query.isPending ? <Loading label="Reading the saved exports" /> : null}
    {query.isError ? <ErrorState error={query.error} retry={() => void query.refetch()} /> : null}
    {query.data ? <>
      <Format format={query.data.format} />
      <div className="run-elsewhere__source">
        <h3>Saved exports</h3>
        {query.data.exports.length === 0
          ? <Empty title="No exports yet" hint={<>An export appears here once one is made, with its checks and files.
              Exports are deleted in <Link to="/storage">Storage</Link>, under Other saved records.</>} />
          : <>
            <p>
              <span className="num">{formatCount(query.data.usage.count)}</span> of at most <span className="num">{formatCount(query.data.usage.max_count)}</span>,
              {" "}<span className="num">{formatBytes(query.data.usage.bytes)}</span> of <span className="num">{formatBytes(query.data.usage.max_bytes)}</span>.
              Delete one in <Link to="/storage">Storage</Link>, under Other saved records.
            </p>
            <ul className="run-elsewhere__exports">{query.data.exports.map(report => <ExportCard key={report.id} report={report} rules={data.rules} />)}</ul>
          </>}
      </div>
    </> : null}
  </section>;
}
