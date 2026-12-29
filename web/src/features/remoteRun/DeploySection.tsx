/**
 * Train → Run elsewhere, part 4: Deploy and compare (connects out), lab-4gh.10 phase 3.
 *
 * Every request is shown before it is sent: **Show what will be sent** asks the lab for the
 * deploy plan (local), and **Deploy** is enabled only while that plan is on screen; it then
 * asks once more, naming the host and the bytes. Only three presses connect out (Send to
 * Cloudflare, Run on Workers AI, Delete it on Cloudflare), each with the account ID and token
 * typed here. The token is read from its field when pressed and the field is emptied at
 * once: it is never in React state, the browser's storage or the address. A person with no
 * account sees the recorded-evidence part, which shows the plan for the lab's test adapter.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, type RefObject, useEffect, useId, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import { AskFirst } from "../../components/AskFirst";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  type AnyPlan, type DeployPlan, type DeployRecord, type DeployState, type DeployStep, type ExportReport, type HereResult,
  type PlanField, type PlanRequest, type RemoteRunAdapters, type Rules, type SendFailure, type ThereResult,
  comparePlan, deleteDeploy, deployQuery, forgetDeploy, longDate, remoteRunDeploysQuery, remoteRunEvidenceQuery,
  remoteRunExportsQuery, remoteRunJourneyQuery, runHere, runThere, showPlan, startDeploy, stopDeploy,
} from "./api";

export const EXAMPLE_PROMPT = "[INST] My order arrived damaged. What do I do? [/INST]";
const ACCOUNT = /^[A-Za-z0-9]{1,64}$/;

const STATES: Record<DeployState, string> = {
  sending: "Sending",
  deployed: "Deployed: Cloudflare accepted all three requests",
  failed: "Failed",
  stopped: "Stopped",
  interrupted: "Interrupted: the lab stopped while sending",
  deleted: "Deleted on Workers AI",
  not_found: "Not found on your account",
};
const OUTCOMES: Record<DeployStep["outcome"], string> = {
  "not sent": "Not sent", sending: "Sending", done: "Done", failed: "Failed",
};

function bytes(n: number): ReactNode {
  return <><span className="num">{formatCount(n)}</span> bytes</>;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
}

/** Text with its control characters (other than a line break or tab) written as `\x` and their code, so none is drawn invisibly. */
export function visible(text: string): string {
  return text.replace(/[\u0000-\u0008\u000B-\u001F\u007F-\u009F]/g, c => `\\x${c.charCodeAt(0).toString(16).padStart(2, "0")}`);
}

function milliseconds(value: number): string {
  return `${value < 10 ? value.toFixed(2) : value.toFixed(0)} ms`;
}

// ---------------------------------------------------------------- the plan, as a list

function Backing({ field, rules }: { field: PlanField; rules: Rules }) {
  if (field.not_verified) {
    const why = rules.not_checked.find(item => item.id === field.not_verified);
    return <span className="run-elsewhere__unverified">Not verified{field.why ? `: ${field.why}` : why ? `: ${why.why}` : ""}</span>;
  }
  const pages = [...new Set(field.facts.map(id => rules.facts.find(fact => fact.id === id)?.page).filter(Boolean))]
    .map(page => rules.pages[page!]?.title).filter(Boolean);
  return <span className="run-elsewhere__backed">{field.why ? `${field.why} ` : ""}As quoted from {pages.join("; ")}, read {longDate(rules.read)}.</span>;
}

function Fields({ label, fields, rules }: { label: string; fields: PlanField[]; rules: Rules }) {
  if (!fields.length) return null;
  return <div>
    <h5>{label}</h5>
    <ul className="run-elsewhere__fields">
      {fields.map(field => <li key={field.name}>
        <code>{field.name}</code>: <code>{String(field.value)}</code> <Backing field={field} rules={rules} />
      </li>)}
    </ul>
  </div>;
}

function RequestItem({ request, rules }: { request: PlanRequest; rules: Rules }) {
  const unchecked = request.not_verified.map(id => rules.not_checked.find(item => item.id === id)).filter(Boolean);
  return <li className="run-elsewhere__request">
    <p><strong>{request.purpose}</strong></p>
    <p><code className="run-elsewhere__address">{request.method} {request.address}</code></p>
    <Fields label="Headers" fields={request.headers} rules={rules} />
    {request.body.kind === "none"
      ? <p>No body.</p>
      : <>
        <Fields label={request.body.kind === "json" ? "JSON body" : "Form fields (multipart)"} fields={request.body.fields} rules={rules} />
        {request.body.text ? <pre className="run-elsewhere__code">{request.body.text}</pre> : null}
        <p>Body: {bytes(request.body.bytes)}{request.body.framing_bytes
          ? <>, of which {bytes(request.body.framing_bytes)} are the form's own lines around the file</> : null}.</p>
      </>}
    <Fields label="What the lab reads from the reply" fields={request.reply_used} rules={rules} />
    {unchecked.map(item => <p key={item!.id} className="run-elsewhere__unverified">Not verified: {item!.what} {item!.why}</p>)}
  </li>;
}

export function PlanList({ plan, rules, label }: { plan: AnyPlan; rules: Rules; label: string }) {
  return <div className="run-elsewhere__plan">
    <ol className="run-elsewhere__requests" aria-label={label}>
      {plan.requests.map(request => <RequestItem key={request.n} request={request} rules={rules} />)}
    </ol>
    <p>
      {plan.requests.length === 1 ? "One request" : `${plan.requests.length} requests`}, all to <code>{plan.host}</code>,
      {" "}{bytes(plan.total_bytes)} of bodies in all. The token is shown as <code>Bearer &lt;your API token&gt;</code>: it is
      {" "}never part of a plan. Plan SHA-256 <code>{plan.sha256}</code>.
    </p>
    <p>With every request the lab also sends only these headers: {plan.client_headers.map((header, index) => <span key={header.name}>
      {index ? "; " : ""}<code>{header.name}: {header.value}</code> ({header.why.replace(/\.$/, "")})</span>)}.</p>
    {"not_sent" in plan ? <p>Not sent: {plan.not_sent.join("; ")}.</p> : null}
  </div>;
}

// ---------------------------------------------------------------- fields: export, account ID, token

interface Secrets {
  account: string;
  setAccount: (value: string) => void;
  hasToken: boolean;
  /** Reads the token from its field and empties the field, so the page holds it only for this one request. */
  takeToken: () => string;
}

interface TokenField {
  /** The token's field: uncontrolled, so the token is never in React state. */
  field: RefObject<HTMLInputElement | null>;
  setHasToken: (value: boolean) => void;
}

function useSecrets(): Secrets & TokenField {
  const [account, setAccount] = useState("");
  const [hasToken, setHasToken] = useState(false);
  const field = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const input = field.current;
    return () => { if (input) input.value = ""; };
  }, []);
  const takeToken = () => {
    const value = field.current?.value.trim() ?? "";
    if (field.current) field.current.value = "";
    setHasToken(false);
    return value;
  };
  return { account, setAccount, hasToken, takeToken, field, setHasToken };
}

function Failure({ failure, error }: { failure?: SendFailure | null; error?: unknown }) {
  const fields = error instanceof ApiError ? error.fields : {};
  const found = failure ?? (fields["failure"] as SendFailure | undefined) ?? null;
  // ErrorState is an alert itself, so the wrapper is one only when it says the failure in its own words.
  return <div className="run-elsewhere__failure" role={error ? undefined : "alert"}>
    {error ? <ErrorState error={error} /> : <p>{found?.message}</p>}
    {found ? <p>
      {found.request ? `Request ${found.request}` : "The action"}{found.status ? `, Cloudflare's status ${found.status}` : ""}.
      {" "}{found.may_have_arrived ? "What was sent may have reached Cloudflare." : "Nothing was sent for it."} Nothing was retried.
    </p> : null}
  </div>;
}

// ---------------------------------------------------------------- a deploy, and its record

function Steps({ steps }: { steps: DeployStep[] }) {
  return <TableScroll label="Requests sent">
    <table className="data-table">
      <caption className="visually-hidden">Requests sent</caption>
      <thead><tr><th scope="col">Request</th><th scope="col">Outcome</th><th scope="col">Status</th><th scope="col">Time</th></tr></thead>
      <tbody>{steps.map(step => <tr key={step.n}>
        <th scope="row">{step.n}. <code>{step.method} {step.path}</code></th>
        <td>{OUTCOMES[step.outcome]}</td>
        <td>{step.status ?? "none"}</td>
        <td>{step.milliseconds === null ? "not measured" : milliseconds(step.milliseconds)}</td>
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

function onAccount(record: DeployRecord): string {
  if (record.state === "deleted") return "The fine-tune was deleted from your account.";
  if (record.state === "not_found") return "The fine-tune was not on your account when the lab looked.";
  if (record.created_on_account === true) return `A fine-tune named ${record.finetune_name} is on your account.`;
  if (record.created_on_account === "unknown") return `A fine-tune named ${record.finetune_name} may be on your account: the lab cannot tell.`;
  return "Nothing was created on your account.";
}

function RecordCard({ record, secrets, rules, onForgotten }: {
  record: DeployRecord; secrets: Secrets; rules: Rules; onForgotten: () => void;
}) {
  const client = useQueryClient();
  const [asking, setAsking] = useState<"delete" | "forget" | null>(null);
  // The question's button goes when it is answered, so focus moves to something still drawn:
  // this record's heading, which says the outcome, or the deploy records once it is forgotten.
  const heading = useRef<HTMLHeadingElement>(null);
  const refresh = () => void client.invalidateQueries({ queryKey: remoteRunDeploysQuery.queryKey });
  const remove = useMutation({
    mutationFn: () => deleteDeploy(record.id, secrets.account, secrets.takeToken()),
    onSettled: refresh,
  });
  const forget = useMutation({ mutationFn: () => forgetDeploy(record.id), onSuccess: () => { refresh(); onForgotten(); } });
  const stop = useMutation({ mutationFn: () => stopDeploy(record.id) });
  // While a deploy sends, its record is read again every half second until it ends.
  const live = useQuery({ ...deployQuery(record.id), enabled: record.live,
    refetchInterval: query => query.state.data && !query.state.data.live ? false : 500 });
  // The polled copy only while the list still says sending; after that the list's copy is newer
  // (a delete changes it, and the polled copy would still say deployed).
  const shown = record.live && live.data ? live.data : record;
  const ended = record.live && live.data !== undefined && !live.data.live;
  useEffect(() => {
    if (!ended) return;
    void client.invalidateQueries({ queryKey: remoteRunDeploysQuery.queryKey });
    // The path's send box says whether a deploy created a fine-tune.
    void client.invalidateQueries({ queryKey: remoteRunJourneyQuery.queryKey });
  }, [ended, client]);
  const gone = shown.state === "deleted" || shown.state === "not_found";
  const canDelete = !shown.live && !gone && ACCOUNT.test(secrets.account) && secrets.hasToken;
  return <li className="run-elsewhere__export">
    <h4 tabIndex={-1} ref={heading}><code>{shown.finetune_name}</code>: {STATES[shown.state]}{shown.stand_in ? " (stand-in, not Cloudflare)" : ""}</h4>
    <p>
      Made {new Date(shown.created_at).toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short", timeZone: "UTC" })} UTC
      {" "}for <code>{shown.model_id}</code>. {onAccount(shown)}
      {shown.finetune_id_last4 ? <> Its id ends <code>{shown.finetune_id_last4}</code>.</> : null}
    </p>
    <Steps steps={shown.requests} />
    {shown.failure ? <Failure failure={shown.failure} /> : null}
    {shown.live ? <>
      <Explained action="remoteRun.deploy.stop">
        {control => <button type="button" className="button" {...control} disabled={stop.isPending} onClick={() => stop.mutate()}>Stop</button>}
      </Explained>
      {stop.isSuccess ? <p role="status">{stop.data.note}</p> : null}
    </> : null}
    {!gone ? <details>
      <summary>Delete it from your account</summary>
      <p>
        Type the account ID this deploy used and a token above. The lab checks the account ID against its record before
        anything is sent, then sends these two requests. After a restart it finds the fine-tune again by its name.
      </p>
      <PlanList plan={shown.delete_plan} rules={rules} label={`What Delete on Workers AI sends for ${shown.finetune_name}`} />
      <p>By hand: <code>{shown.delete_plan.command}</code>, or in Cloudflare's dashboard under Workers AI.</p>
      <Explained action="remoteRun.deploy.delete">
        {control => <button type="button" className="button" {...control} disabled={!canDelete || remove.isPending}
          onClick={() => setAsking("delete")}>Delete on Workers AI</button>}
      </Explained>
      {!canDelete && !shown.live ? <p className="section__note">Type the account ID and a token above to delete it.</p> : null}
    </details> : null}
    {asking === "delete" ? <AskFirst title="Delete this fine-tune on Cloudflare?" keepLabel="Keep it" onKeep={() => setAsking(null)}
      confirm={<Explained action="remoteRun.deploy.delete_confirm">
        {control => <button type="button" className="button button--danger" {...control}
          onClick={() => { setAsking(null); heading.current?.focus(); remove.mutate(); }}>Delete it on Cloudflare</button>}
      </Explained>}>
      <p>Two requests to <code>api.cloudflare.com</code>: list your fine-tunes, then delete <code>{shown.finetune_name}</code>.
        Any request still using it will fail.</p>
    </AskFirst> : null}
    {remove.isPending ? <Loading label="Deleting on Workers AI" /> : null}
    {remove.isError ? <Failure error={remove.error} /> : null}
    {remove.isSuccess ? <p role="status">{remove.data.outcome === "deleted" ? "Deleted on Workers AI." : "Not found on your account; nothing was deleted."}</p> : null}
    {!shown.live ? <Explained action="remoteRun.deploy.forget">
      {control => <button type="button" className="button" {...control} onClick={() => setAsking("forget")}>Forget this record</button>}
    </Explained> : null}
    {asking === "forget" ? <AskFirst title="Forget this deploy record?" keepLabel="Keep it" onKeep={() => setAsking(null)}
      confirm={<Explained action="remoteRun.deploy.forget_confirm">
        {control => <button type="button" className="button button--danger" {...control}
          onClick={() => { setAsking(null); heading.current?.focus(); forget.mutate(); }}>Forget it</button>}
      </Explained>}>
      <p>{gone ? "The lab's record goes; nothing is on your account." :
        "The lab's record goes, and with it the lab's way to find and delete this fine-tune. It stays on your account: delete it there by hand."}</p>
    </AskFirst> : null}
    {forget.isError ? <ErrorState error={forget.error} /> : null}
  </li>;
}

// ---------------------------------------------------------------- compare here and there

function Comparison({ here, there, rules, standIn }: { here: HereResult | null; there: ThereResult | null; rules: Rules; standIn: boolean }) {
  if (!here && !there) return null;
  // In the browser tests' lab the lab's stand-in answers, and its figures are not Cloudflare's.
  const who = standIn ? "the stand-in" : "Cloudflare";
  const free = rules.facts.find(fact => fact.id === "lora_beta_free");
  const usage = (key: "prompt_tokens" | "completion_tokens") => {
    const values = there?.runs.map(run => run.usage?.[key]).filter((value): value is number => typeof value === "number") ?? [];
    return values.length ? formatCount(values[0]!) + ` (reported by ${who})` : "not reported";
  };
  const rows: [string, ReactNode, ReactNode, string][] = [
    ["Prompt SHA-256", here ? <code>{here.prompt_sha256}</code> : "not run", there ? <code>{there.plan.prompt_sha256}</code> : "not run",
      "Measured: the bytes given to each side"],
    ["Prompt tokens", here ? `${formatCount(here.prompt_tokens)} (${here.tokens})` : "not run", there ? usage("prompt_tokens") : "not run",
      `Here counted by the lab; there as ${who} reports it`],
    ["Reply tokens", here ? formatCount(here.runs[0]!.reply_tokens) : "not run", there ? usage("completion_tokens") : "not run",
      `Here counted by the lab; there as ${who} reports it`],
    ["Total time, median of 3", here ? milliseconds(here.median_milliseconds) : "not run",
      there ? milliseconds(median(there.runs.map(run => run.milliseconds))) : "not run",
      "Measured by the lab's clock. There includes the network and any cold start, which the lab cannot separate"],
    ["Each run", here ? here.runs.map(run => milliseconds(run.milliseconds)).join(", ") : "not run",
      there ? there.runs.map(run => milliseconds(run.milliseconds)).join(", ") : "not run", "Measured"],
    ["Time to first token, median", here ? milliseconds(median(here.runs.map(run => run.first_token_milliseconds))) : "not run",
      "not measured: the lab asks without streaming", "Measured here only"],
    ["Load time", here ? milliseconds(here.load_milliseconds) : "not run",
      "not visible: any loading on Cloudflare's side is inside the total", "Measured here once; not observable there"],
    ["Price", "no price: electricity is not worked out",
      `No published rate for this model, as recorded on ${longDate(rules.read)}. Cloudflare's LoRA page: "${free?.quote ?? ""}"`,
      "Never measured"],
    ["Reply", here ? <span className="run-elsewhere__reply">{visible(here.runs[0]!.text)}</span> : "not run",
      there ? <span className="run-elsewhere__reply">{visible(there.runs[0]?.text ?? "no text in the reply")}</span> : "not run",
      "Measured: the text each side returned. Here it means nothing: the tiny model's weights are random. Control characters are shown as \\x and their code"],
  ];
  return <>
    <p className="run-elsewhere__band">
      The two sides are different models. Here is a tiny model with Mistral's layout and random weights, because Run here does
      not load Mistral 7B, even when its files are downloaded; there is Mistral 7B on Workers AI. So this table shows the steps and what each side
      reports, not whether the adapter works or how good its replies are.
    </p>
    <TableScroll label="Here and there, side by side">
      <table className="data-table">
        <caption className="visually-hidden">Here and there, side by side</caption>
        <thead><tr><th scope="col">Row</th><th scope="col">Here (this computer, the tiny random-weight model)</th><th scope="col">{standIn ? "There (the lab's stand-in for Workers AI, not Cloudflare)" : "There (Workers AI, Mistral 7B with your fine-tune)"}</th><th scope="col">Label</th></tr></thead>
        <tbody>{rows.map(([name, a, b, label]) => <tr key={name}><th scope="row">{name}</th><td>{a}</td><td>{b}</td><td>{label}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p className="section__note">Three runs each way are not a benchmark. The lab cannot see inside Cloudflare: it compares only what comes back.</p>
    {here ? <p className="run-elsewhere__band">
      Here: {here.model} {here.settings.decoding.charAt(0).toUpperCase() + here.settings.decoding.slice(1)}.
    </p> : null}
  </>;
}

function Compare({ report, deployed, secrets, rules, standIn }: {
  report: ExportReport; deployed: DeployRecord | undefined; secrets: Secrets; rules: Rules; standIn: boolean;
}) {
  const [prompt, setPrompt] = useState(EXAMPLE_PROMPT);
  const [results, setResults] = useState<{ here: HereResult | null; there: ThereResult | null }>({ here: null, there: null });
  const id = useId();
  useEffect(() => setResults({ here: null, there: null }), [report.id, prompt]);
  const here = useMutation({ mutationFn: () => runHere(report.id, prompt), onSuccess: data => setResults(now => ({ ...now, here: data })) });
  const there = useMutation({
    mutationFn: () => runThere(report.id, deployed!.id, prompt, secrets.account, secrets.takeToken()),
    onSuccess: data => setResults(now => ({ ...now, there: data })),
  });
  const plan = useQuery({
    queryKey: ["remoteRun", "comparePlan", deployed?.id, prompt],
    queryFn: () => comparePlan(deployed!.id, prompt),
    enabled: Boolean(deployed) && prompt.trim() !== "",
  });
  const canThere = Boolean(deployed) && ACCOUNT.test(secrets.account) && secrets.hasToken && prompt.trim() !== "";
  // Run here and Run on Workers AI are disabled while they run, which would leave focus on a disabled
  // button: it moves to what came back, a box drawn on every render, so a result or a poll landing
  // later does not take it away (lab-rok). Set after the render that follows the press, not before.
  const outcome = useRef<HTMLDivElement>(null);
  const [moveFocus, setMoveFocus] = useState(0);
  useEffect(() => {
    if (moveFocus) outcome.current?.focus();
  }, [moveFocus]);
  return <div className="run-elsewhere__source">
    <h3>Compare here and there</h3>
    <p>
      The same prompt, as the same text, given to both sides; the lab writes the template itself and asks Cloudflare to add
      none (<code>raw: true</code>). At most {formatCount(32)} new tokens each way, seed 42, three runs each way.
    </p>
    <p className="run-elsewhere__band">
      Run here does not load Mistral 7B, even when its files are downloaded: it runs the adapter on a tiny model with Mistral’s layout and
      random weights, sized from the adapter, and refuses an adapter for a model more than {formatCount(512)} wide or deeper than 8 layers. So an
      adapter trained for the real Mistral 7B cannot be compared here; a comparison shows the steps and what each side reports, not how well
      the adapter works.
    </p>
    <Explained id="remoteRun.compare.prompt">
      {control => <label className="field" htmlFor={id}><span className="field__label">Prompt</span>
        <textarea {...control} id={id} className="field__input" rows={3} value={prompt} maxLength={2000}
          onChange={event => setPrompt(event.target.value)} /></label>}
    </Explained>
    <div className="run-elsewhere__buttons">
      <Explained action="remoteRun.compare.here">
        {control => <button type="button" className="button" {...control} disabled={here.isPending || prompt.trim() === ""}
          onClick={() => { here.mutate(); setMoveFocus(n => n + 1); }}>Run here</button>}
      </Explained>
      <Explained action="remoteRun.compare.there">
        {control => <button type="button" className="button" {...control} disabled={!canThere || there.isPending}
          onClick={() => { there.mutate(); setMoveFocus(n => n + 1); }}>Run on Workers AI</button>}
      </Explained>
    </div>
    {!deployed ? <p className="section__note">Run on Workers AI needs this export deployed first.</p>
      : !canThere ? <p className="section__note">Type the account ID and a token above to run on Workers AI.</p> : null}
    {deployed ? <details>
      <summary>What Run on Workers AI sends, three times</summary>
      {plan.isPending ? <Loading label="Making the plan" /> : null}
      {plan.isError ? <ErrorState error={plan.error} retry={() => void plan.refetch()} /> : null}
      {plan.data ? <PlanList plan={plan.data} rules={rules} label="What Run on Workers AI sends" /> : null}
    </details> : null}
    <div ref={outcome} tabIndex={-1} role="group" aria-label="What came back from Run here and Run on Workers AI" className="run-elsewhere__outcome">
      {here.isPending ? <Loading label="Running here on the tiny model" /> : null}
      {here.isError ? <ErrorState error={here.error} /> : null}
      {there.isPending ? <Loading label="Running on Workers AI" /> : null}
      {there.isError ? <Failure error={there.error} /> : null}
      <Comparison here={results.here} there={results.there} rules={rules} standIn={standIn} />
    </div>
  </div>;
}

// ---------------------------------------------------------------- the section

function Evidence({ rules, open }: { rules: Rules; open: boolean }) {
  const query = useQuery(remoteRunEvidenceQuery);
  return <details className="run-elsewhere__source" open={open}>
    <summary>What a recorded run looked like</summary>
    {query.isPending ? <Loading label="Reading the recorded evidence" /> : null}
    {query.isError ? <ErrorState error={query.error} retry={() => void query.refetch()} /> : null}
    {query.data ? <>
      <p className="run-elsewhere__band">{query.data.recorded_why}</p>
      <h4>{query.data.example.label}</h4>
      <p>{query.data.example.plan.creates.text}</p>
      <PlanList plan={query.data.example.plan} rules={rules} label="The example plan's requests" />
    </> : null}
  </details>;
}

function Deploy({ reports, rules, secrets }: { reports: ExportReport[]; rules: Rules; secrets: Secrets & TokenField }) {
  const client = useQueryClient();
  const [chosen, setChosen] = useState(reports[0]!.id);
  const [plan, setPlan] = useState<DeployPlan | null>(null);
  const [asking, setAsking] = useState(false);
  const selectId = useId();
  const accountId = useId();
  const tokenId = useId();
  const report = reports.find(item => item.id === chosen) ?? reports[0]!;
  const deploys = useQuery(remoteRunDeploysQuery);
  // Send to Cloudflare goes with its question, and Deploy is disabled while it sends: focus moves to
  // the line that says how the send went, then to the deploy records when it was accepted.
  const outcome = useRef<HTMLDivElement>(null);
  const recordsHeading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { setPlan(null); setAsking(false); }, [chosen, secrets.account]);
  const make = useMutation({ mutationFn: () => showPlan(report.id, secrets.account), onSuccess: setPlan });
  const send = useMutation({
    mutationFn: () => startDeploy(report.id, plan!.sha256, secrets.takeToken()),
    onSuccess: () => {
      setPlan(null);
      void client.invalidateQueries({ queryKey: remoteRunDeploysQuery.queryKey });
      recordsHeading.current?.focus();
    },
  });
  const accountOk = ACCOUNT.test(secrets.account);
  const records = deploys.data?.deploys ?? [];
  const deployed = records.find(record => record.export_id === report.id && record.state === "deployed");
  return <>
    <Explained id="remoteRun.deploy.export">
      {control => <label className="field" htmlFor={selectId}><span className="field__label">Export to deploy</span>
        <select {...control} id={selectId} className="field__input" value={report.id} onChange={event => setChosen(event.target.value)}>
          {reports.map(item => <option key={item.id} value={item.id}>
            {(item.source.name ?? item.source.kind)} {item.source.id}{item.source.step === null ? "" : `, step ${item.source.step}`} ({item.id.slice(0, 8)})
          </option>)}
        </select></label>}
    </Explained>
    <Explained id="remoteRun.deploy.account">
      {control => <label className="field" htmlFor={accountId}><span className="field__label">Account ID</span>
        <input {...control} id={accountId} className="field__input" autoComplete="off" spellCheck={false} value={secrets.account}
          onChange={event => secrets.setAccount(event.target.value.trim())} /></label>}
    </Explained>
    <Explained id="remoteRun.deploy.token">
      {control => <label className="field" htmlFor={tokenId}><span className="field__label">API token</span>
        <input {...control} id={tokenId} ref={secrets.field} className="field__input" type="password" autoComplete="off"
          spellCheck={false} defaultValue="" onInput={event => secrets.setHasToken(event.currentTarget.value.trim() !== "")} /></label>}
    </Explained>
    <p className="section__note">
      The token stays in this page only until you press a button that sends, and in the lab server's memory for the length of
      that one action (a deploy is three requests). It is not saved, logged or shown again. Closing or reloading the page forgets it.
      {secrets.account && !accountOk ? " An account ID is letters and digits only." : ""}
    </p>
    <div className="run-elsewhere__buttons">
      <Explained action="remoteRun.plan.show">
        {control => <button type="button" className="button" {...control} disabled={!accountOk || make.isPending}
          onClick={() => make.mutate()}>Show what will be sent</button>}
      </Explained>
      <Explained action="remoteRun.deploy.start">
        {control => <button type="button" className="button" {...control} disabled={!plan || !secrets.hasToken || send.isPending}
          onClick={() => setAsking(true)}>Deploy</button>}
      </Explained>
    </div>
    {!accountOk ? <p className="section__note">Type your account ID to see the plan; nothing is sent to make it.</p>
      : !plan ? <p className="section__note">Deploy is offered once the plan is on screen.</p>
        : !secrets.hasToken ? <p className="section__note">Type a token to deploy.</p> : null}
    {make.isPending ? <Loading label="Making the plan" /> : null}
    {make.isError ? <ErrorState error={make.error} /> : null}
    {plan ? <div className="run-elsewhere__path">
      <h4>What Deploy will send</h4>
      <p>{plan.creates.text} Cloudflare allows {formatCount(plan.creates.limit.value)}; how many you have used is not known to the lab: it asks Cloudflare nothing before or during a deploy.
        Its files cannot be changed after upload: a change means a new fine-tune.</p>
      <PlanList plan={plan} rules={rules} label="What Deploy will send" />
    </div> : null}
    {asking && plan ? <AskFirst title="Send this plan to Cloudflare?" keepLabel="Not now" onKeep={() => setAsking(false)}
      confirm={<Explained action="remoteRun.deploy.confirm">
        {control => <button type="button" className="button button--primary" {...control}
          onClick={() => { setAsking(false); outcome.current?.focus(); send.mutate(); }}>Send to Cloudflare</button>}
      </Explained>}>
      <p>{plan.requests.length} requests to <code>{plan.host}</code>, {bytes(plan.total_bytes)} of bodies, creating a fine-tune named
        {" "}<code>{plan.finetune_name}</code> on your account. A request already sent cannot be taken back.</p>
    </AskFirst> : null}
    <div ref={outcome} tabIndex={-1}>
      {send.isPending ? <Loading label="Starting the deploy" /> : null}
      {send.isError ? <Failure error={send.error} /> : null}
    </div>
    <div className="run-elsewhere__source">
      <h3 tabIndex={-1} ref={recordsHeading}>Deploys</h3>
      {deploys.isPending ? <Loading label="Reading the deploy records" /> : null}
      {deploys.isError ? <ErrorState error={deploys.error} retry={() => void deploys.refetch()} /> : null}
      {deploys.data && records.length === 0 ? <Empty title="No deploys yet"
        hint="A deploy is listed here with each request's status, kept without your token or account ID, so it can be deleted later, even after a restart." /> : null}
      {records.length ? <ul className="run-elsewhere__exports">
        {records.map(record => <RecordCard key={record.id} record={record} secrets={secrets} rules={rules}
          onForgotten={() => recordsHeading.current?.focus()} />)}
      </ul> : null}
    </div>
    <Compare report={report} deployed={deployed} secrets={secrets} rules={rules} standIn={deploys.data?.stand_in ?? false} />
  </>;
}

export function DeploySection({ data }: { data: RemoteRunAdapters }) {
  const exportsQuery = useQuery(remoteRunExportsQuery);
  const deploys = useQuery(remoteRunDeploysQuery);
  const secrets = useSecrets();
  const reports = exportsQuery.data?.exports ?? [];
  return <section className="run-elsewhere__section" aria-labelledby="run-elsewhere-deploy">
    <h2 id="run-elsewhere-deploy">Deploy and compare (connects out)</h2>
    {deploys.data?.stand_in ? <p className="run-elsewhere__band" role="note">
      Stand-in: this lab answers Cloudflare's requests with its own stand-in, for the browser tests. Nothing is sent to
      Cloudflare, and no deploy, reply or deletion here is real.
    </p> : null}
    <p>
      This part sends your adapter to Cloudflare. It needs your own Cloudflare <GlossaryTerm term="Account ID">account ID</GlossaryTerm> and
      {" "}<GlossaryTerm term="Cloudflare API token">API token</GlossaryTerm>. Nothing is sent until you press Deploy and then Send to
      {" "}Cloudflare; before that the lab shows the <GlossaryTerm term="Deploy plan">deploy plan</GlossaryTerm>: every request it would send.
      A deploy makes a <GlossaryTerm term="Workers AI fine-tune">fine-tune</GlossaryTerm> on your account.
    </p>
    <p className="run-elsewhere__band">
      Nothing here says an adapter will work on Workers AI. Cloudflare's pages do not state the tensor names or the number type
      the file must hold, and no deploy from this lab has been tried yet: the first real one is the test.
    </p>
    <Evidence rules={data.rules} open={(deploys.data?.deploys.length ?? 0) === 0} />
    {exportsQuery.isPending ? <Loading label="Reading the exports to deploy" /> : null}
    {exportsQuery.isError ? <ErrorState error={exportsQuery.error} retry={() => void exportsQuery.refetch()} /> : null}
    {exportsQuery.data && reports.length === 0 ? <>
      <Empty title="No export to deploy" hint="Show what will be sent needs an export, and none is saved: no adapter the lab trains can be exported yet (part 3)." />
      <div className="run-elsewhere__buttons">
        <Explained action="remoteRun.plan.show">
          {control => <button type="button" className="button" {...control} disabled>Show what will be sent</button>}
        </Explained>
      </div>
    </> : null}
    {reports.length ? <Deploy reports={reports} rules={data.rules} secrets={secrets} /> : null}
  </section>;
}

