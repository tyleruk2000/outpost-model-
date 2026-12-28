/**
 * Train → Run elsewhere (`/train/run-elsewhere`, lab-4gh.10 phases 1 to 5): could an
 * adapter trained here run on Cloudflare Workers AI? Where the lesson sits comes first
 * (`WhereThisSits`, the path as a flow, drawn whatever the adapters' check says), then the
 * answer, then the
 * smallest real path, each kind of adapter the lab trains, the person's saved ones,
 * Mistral 7B's download and training commands (`MistralSection`), the local export (`ExportSection`), the deploy plan, deploy and comparison (`DeploySection`)
 * and the dated record of Cloudflare's rules every check rests on. The rules are a record
 * in the lab, read from Cloudflare's pages on one date; an export is written in the lab's
 * data folder. Only three presses in part 4 connect out, each with the person's own account
 * ID and token.
 */

import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link } from "react-router";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  type AdapterKind, type Assessment, type Outcome, type RemoteRunAdapters, type Rules,
  longDate, remoteRunAdaptersQuery,
} from "./api";
import { DeploySection } from "./DeploySection";
import { ExportSection } from "./ExportSection";
import { MistralSection } from "./MistralSection";
import { WhereThisSits } from "./WhereThisSits";
import "./remoteRun.css";

const OUTCOMES: Record<Outcome, string> = {
  pass: "Meets the rule",
  fail: "Does not meet the rule",
  not_stated: "Not stated by Cloudflare",
  not_worked_out: "Not worked out",
};

const REASONS: Record<NonNullable<Assessment["reason"]>, string> = {
  wrong_base: "wrong base",
  model_type_not_allowed: "model type not allowed",
  rank_too_large: "rank too large",
  file_too_large: "file too large",
};

function verdictText(assessment: Assessment): string {
  if (assessment.verdict === "can_export") return "Meets every stated rule";
  return `Cannot run there: ${REASONS[assessment.reason ?? "wrong_base"]}`;
}

function Verdict({ assessment }: { assessment: Assessment }) {
  return <span className="run-elsewhere__verdict" data-verdict={assessment.verdict}>{verdictText(assessment)}</span>;
}

function factSource(rules: Rules, id: string): ReactNode {
  const fact = rules.facts.find(item => item.id === id);
  if (!fact) return null;
  const page = rules.pages[fact.page];
  if (!page) return null;
  return <li key={id}>
    <blockquote className="run-elsewhere__quote">{fact.quote}</blockquote>
    <p className="run-elsewhere__cite">
      {page.title}, <code>{page.address}</code>, read {longDate(rules.read)}{page.date_modified ? ` (page dated ${longDate(page.date_modified)})` : ""}
    </p>
  </li>;
}

/** Every check of one assessment: value, rule, outcome, and each rule's quoted source. */
function Checks({ name, assessment, rules }: { name: string; assessment: Assessment; rules: Rules }) {
  const label = `Checks for ${name}`;
  return <div className="run-elsewhere__checks">
    <TableScroll label={label}>
      <table className="data-table">
        <caption className="visually-hidden">{label}</caption>
        <thead><tr><th scope="col">Check</th><th scope="col">Outcome</th><th scope="col">This adapter</th><th scope="col">Cloudflare's rule</th></tr></thead>
        <tbody>
          {assessment.checks.map(check => <tr key={check.id}>
            <th scope="row">{check.label}</th>
            <td><span className="run-elsewhere__outcome" data-outcome={check.outcome}>{OUTCOMES[check.outcome]}</span></td>
            <td>{check.value}</td>
            <td>{check.rule}</td>
          </tr>)}
        </tbody>
      </table>
    </TableScroll>
    <ul className="run-elsewhere__notes">
      {assessment.checks.filter(check => check.detail).map(check => <li key={check.id}><strong>{check.label}.</strong> {check.detail}</li>)}
    </ul>
    <details className="run-elsewhere__sources">
      <summary>Where each rule comes from</summary>
      {assessment.checks.map(check => <div key={check.id}>
        <h4>{check.label}</h4>
        <ul className="run-elsewhere__quotes">{check.facts.map(id => factSource(rules, id))}</ul>
      </div>)}
    </details>
  </div>;
}

/** "chat lesson adapter" from "Chat lesson adapter"; a name starting with capitals ("GPT-2") stays. */
function lowerFirst(name: string): string {
  return /^[A-Z][a-z]/.test(name) ? name.charAt(0).toLowerCase() + name.slice(1) : name;
}

function labBases(kinds: AdapterKind[]): string {
  // "The lab's own GPT" is a phrase, not a name, so it reads in lower case inside the sentence.
  const bases = [...new Set(kinds.map(kind => kind.base.replace(/^The /, "the ")))];
  return bases.length > 1 ? `${bases.slice(0, -1).join(", ")} or ${bases[bases.length - 1]}` : bases[0] ?? "";
}

function Answer({ data }: { data: RemoteRunAdapters }) {
  const { rules, smallest_path: path } = data;
  const mistral = rules.accepted_bases.find(base => base.upstream !== null);
  return <section className="run-elsewhere__section" aria-labelledby="run-elsewhere-answer">
    <h2 id="run-elsewhere-answer">Can it run there?</h2>
    <p className="run-elsewhere__answer">{data.answer}</p>
    <p>
      An <GlossaryTerm term="LoRA">adapter</GlossaryTerm> only works on the exact <GlossaryTerm term="Base model">base model</GlossaryTerm> it
      was trained on. <GlossaryTerm term="Workers AI">Workers AI</GlossaryTerm>, Cloudflare's <GlossaryTerm term="Serverless inference">serverless
      inference</GlossaryTerm> service, applies adapters only to its own <GlossaryTerm term="Accepted base">accepted bases</GlossaryTerm>:
      {" "}{rules.accepted_bases.length} models, as recorded from Cloudflare's pages on {longDate(rules.read)}.
      {data.can_any_run
        ? ` Of the bases the lab trains adapters for (${labBases(data.lab_kinds)}), only ${path.base} is on the list.`
        : ` The lab trains adapters for ${labBases(data.lab_kinds)}, and none of those is on the list.`}
    </p>
    <div className="run-elsewhere__path">
      <h3>The smallest real path</h3>
      <p>
        Train an adapter on {path.base}{mistral ? <>, which Workers AI serves as <code>{mistral.model_id}</code></> : null}.
        Its name says 7B, the smallest of the {rules.accepted_bases.length}. To make one, download the base and run the training command
        in a terminal, both under Mistral 7B on this computer, below. When this part was written that training had never finished: on
        the Mac the lesson was built on, it stopped while the model was loading.
      </p>
      <p><Verdict assessment={path.assessment} /> (worked out, not measured)</p>
      <Checks name={path.name} assessment={path.assessment} rules={rules} />
    </div>
  </section>;
}

function LabKinds({ data }: { data: RemoteRunAdapters }) {
  return <section className="run-elsewhere__section" aria-labelledby="run-elsewhere-kinds">
    <h2 id="run-elsewhere-kinds">What the lab can train</h2>
    <p>Each kind of adapter, checked by the fixed recipe that makes it. Sizes are worked out from the recipe's shapes, not measured.</p>
    <TableScroll label="The lab's adapters against Workers AI's rules">
      <table className="data-table">
        <caption className="visually-hidden">The lab's adapters against Workers AI's rules</caption>
        <thead><tr><th scope="col">Adapter</th><th scope="col">Verdict</th><th scope="col">Base</th><th scope="col">Rank</th></tr></thead>
        <tbody>
          {data.lab_kinds.map(kind => <tr key={kind.id}>
            <th scope="row">{kind.link ? <Link to={kind.link}>{kind.name}</Link> : kind.name}</th>
            <td><Verdict assessment={kind.assessment} /></td>
            <td>{kind.base}</td>
            <td>{kind.rank.join(", ")}</td>
          </tr>)}
        </tbody>
      </table>
    </TableScroll>
    {data.lab_kinds.map(kind => <details key={kind.id} className="run-elsewhere__kind">
      <summary>Every check for the {lowerFirst(kind.name)}</summary>
      <p>Made in {kind.made_in}. Layers: {kind.target_modules.join(", ")}. Number type: {kind.number_type}.</p>
      <Checks name={kind.name} assessment={kind.assessment} rules={data.rules} />
    </details>)}
  </section>;
}

function Saved({ data, retry }: { data: RemoteRunAdapters; retry: () => void }) {
  const shown = data.saved.filter(source => source.error || source.adapters.length);
  return <section className="run-elsewhere__section" aria-labelledby="run-elsewhere-saved">
    <h2 id="run-elsewhere-saved">Your saved adapters</h2>
    <p>Each is checked by the recipe of the kind of run that made it, as the table above; the lab does not open its files here.</p>
    {!shown.length ? <Empty title="No saved adapters yet"
      hint={<>Train one in <Link to="/train/chat-tuning">the chat lesson</Link> or <Link to="/train/fine-tune?origin=qwen">Own chat examples for Qwen</Link>,
        and it is listed here with its verdict.</>} />
      : shown.map(source => <div key={source.id} className="run-elsewhere__source">
        <h3>{source.name}s</h3>
        {source.error ? <ErrorState error={new Error(source.error)} retry={retry} /> : <ul className="run-elsewhere__saved">
          {source.adapters.map(item => <li key={item.id}>
            <Link to={item.link}><code>{item.id}</code></Link>
            {item.steps.length ? ` · saved steps ${item.steps.join(", ")}` : ""}
            {item.rank !== null ? ` · rank ${item.rank}` : ""}
            {" · "}<Verdict assessment={item.assessment} />
          </li>)}
        </ul>}
        {source.left_out ? <p className="section__note">
          Showing <span className="num">{formatCount(source.adapters.length)}</span> of <span className="num">{formatCount(source.total ?? 0)}</span>;
          {" "}<span className="num">{formatCount(source.left_out)}</span> more {source.left_out === 1 ? "is" : "are"} not listed here.
          {" "}<Link to={source.link}>Open them where they were made</Link>.
        </p> : null}
      </div>)}
  </section>;
}

function Record({ rules }: { rules: Rules }) {
  const topics = [...new Set(rules.facts.map(fact => fact.topic))];
  return <section className="run-elsewhere__section" aria-labelledby="run-elsewhere-rules">
    <h2 id="run-elsewhere-rules">Cloudflare's rules, as recorded</h2>
    {rules.overdue && <p className="run-elsewhere__band" role="note">
      This record was due for a fresh check on {longDate(rules.due)}. Cloudflare may have changed its rules since {longDate(rules.read)}.
    </p>}
    <p>
      Read from Cloudflare's documentation on {longDate(rules.read)} and kept in the lab
      (<code>server/modellab/remote_run/workers_ai_rules.json</code>); due for a fresh check by {longDate(rules.due)}.
      The lab does not fetch these pages: every check above uses this record.
    </p>
    <details>
      <summary>The {rules.accepted_bases.length} accepted bases</summary>
      <p>{rules.catalogue_survey.rule} {rules.catalogue_survey.pages_read} model pages were read. {rules.catalogue_survey.note}</p>
      <ul className="run-elsewhere__bases">
        {rules.accepted_bases.map(base => <li key={base.model_id}>
          <code>{base.model_id}</code>: {base.name}.
          {" "}{base.upstream ? <>Upstream weights: <code>{base.upstream}</code>; which exact copy is not stated.</> : "Upstream weights not stated."}
          {base.lora_input ? "" : " Its page lists no lora input."}
        </li>)}
      </ul>
    </details>
    <details>
      <summary>Every recorded quotation ({rules.facts.length})</summary>
      <p>{rules.how_read}</p>
      {topics.map(topic => <div key={topic}>
        <h3 className="run-elsewhere__topic">{topic.charAt(0).toUpperCase() + topic.slice(1)}</h3>
        <ul className="run-elsewhere__quotes">{rules.facts.filter(fact => fact.topic === topic).map(fact => factSource(rules, fact.id))}</ul>
      </div>)}
    </details>
    <details>
      <summary>The saved pages ({Object.keys(rules.pages).length})</summary>
      <p>{rules.saved_copies}</p>
      <ul className="run-elsewhere__copies">
        {Object.entries(rules.pages).map(([key, page]) => <li key={key}>
          <strong>{page.title}</strong>, <code>{page.address}</code>: saved as <code>{page.saved_copy.file}</code>,
          {" "}<span className="num">{formatCount(page.saved_copy.bytes)}</span> bytes, SHA-256 <code>{page.saved_copy.sha256}</code>
        </li>)}
      </ul>
    </details>
    <details>
      <summary>Not checked ({rules.not_checked.length})</summary>
      <ul className="run-elsewhere__unchecked">
        {rules.not_checked.map(item => <li key={item.id}><strong>{item.what}</strong> {item.why}</li>)}
      </ul>
    </details>
  </section>;
}

export function RunElsewhere({ navigation }: { navigation?: ReactNode }) {
  const query = useQuery(remoteRunAdaptersQuery);
  let body;
  if (query.isPending) body = <Loading label="Checking the lab's adapters" />;
  else if (query.isError) body = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  else body = <>
    <Answer data={query.data} />
    <LabKinds data={query.data} />
    <Saved data={query.data} retry={() => void query.refetch()} />
    <MistralSection />
    <ExportSection data={query.data} />
    <DeploySection data={query.data} />
    <Record rules={query.data.rules} />
  </>;
  return <Page title="Run an adapter elsewhere"
    lede="Could an adapter trained here run on Cloudflare Workers AI? Checked against Cloudflare's published rules as recorded on one date. Only Download Mistral 7B (to huggingface.co, with no account), Send to Cloudflare, Run on Workers AI and Delete it on Cloudflare connect out, each when you press it; the last three with your own Cloudflare account.">
    {navigation}
    <div className="run-elsewhere"><WhereThisSits />{body}</div>
  </Page>;
}

export default RunElsewhere;
