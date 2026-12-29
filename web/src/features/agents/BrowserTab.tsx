/**
 * Browser agent (`/agents/browser`, lab-lsz.4): a goal, the page as the model sees it, the
 * action it chooses, and an outcome checked on the site's own state. The browser is a
 * small simulated one over authored pages (`server/modellab/agents/browser.py`); runs come
 * from `server/modellab/agents/browser_runs.py` and are saved like every agents lab run.
 */
import { LOCAL_ONLY_BLOCKED } from "../../components/OllamaLocalOnly";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { intervalNote, unitOf } from "../../components/passRateWords";
import type { Unit } from "../../components/passRateStats";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { SummaryStrip } from "../../components/SummaryStrip";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import { guideHref } from "../../content/guideSlugs";
import { type BrowserPattern, type BrowserRecord, type BrowserTask, type Connection, decide, type Overview, overviewKey,
  type PageElement, type PageView, type RunRecord, type RunSummary, type Snapshot, type Step, startRuns, stopRuns, useRun } from "./api";
import { ContextInspector } from "./ContextInspector";
import { count, DeleteRun, endWord, LEFT_RUNNING, LiveProgress, ms, verdictWord } from "./shared";
import { itemsWords, pounds, productNames } from "./shopWords";
import { shortId } from "../../components/recordNames";

export const browserGuide = guideHref("docs/concepts/browser-agents.md");
const OWASP = "https://genai.owasp.org/llmrisk/llm01-prompt-injection/";
const PLAYWRIGHT = "https://playwright.dev/docs/aria-snapshots";
const PATTERN_ORDER: BrowserPattern[] = ["agent", "script"];

type Action = Extract<Step, { kind: "tool" }>;
const actionsOf = (record: RunRecord): Action[] => record.steps.filter((s): s is Action => s.kind === "tool");

/** "click [6] “Tools”" from a saved action. */
export function actionWords(step: Action): string {
  const args = (step.arguments && typeof step.arguments === "object" ? step.arguments : {}) as Record<string, unknown>;
  const element = args.element != null ? ` [${String(args.element)}]` : "";
  const target = step.target ? ` “${step.target.text}”` : "";
  const text = typeof args.text === "string" ? ` with “${args.text}”` : "";
  return `${step.tool}${element}${target}${text}`;
}

/** The loop a browser agent runs: a drawing of what the lab's code does, not data. */
function LoopIdea() {
  const boxes = [["Goal from", "the person"], ["Page as text", "(observation)"], ["Model chooses", "one action"], ["Host checks it", ""], ["Browser does it", ""]];
  return <figure className="ag-figure">
    <figcaption><strong>The observe-act loop</strong> (a drawing of what the lab’s code does, not measured data)</figcaption>
    <TableScroll label="The observe-act loop, drawn">
      <svg className="br-idea" width={720} height={160} viewBox="0 0 720 160" role="img"
        aria-label="The goal and the page, written as text, go to the model. It chooses one action. The host checks it, the browser does it, and the new page goes back to the model. When the model says it is done, code checks the site's state.">
        {boxes.map(([one, two], i) => <g key={one}>
          <rect className="ag-node__box" x={8 + i * 142} y={20} width={124} height={48} rx={4} />
          <text className="ag-node__label" x={18 + i * 142} y={two ? 40 : 48}>{one}</text>
          {two && <text className="ag-node__label" x={18 + i * 142} y={56}>{two}</text>}
          {i < boxes.length - 1 && <line className="ag-diagram__edge ag-diagram__edge--taken" x1={132 + i * 142} y1={44} x2={150 + i * 142} y2={44} />}
        </g>)}
        <path className="ag-diagram__edge ag-diagram__edge--loop" d="M 638 68 V 100 H 212 V 68" fill="none" />
        <text className="ag-diagram__note" x={330} y={116}>the new page goes back to the model</text>
        <rect className="ag-node__box br-idea__check" x={282} y={128} width={340} height={26} rx={4} />
        <text className="ag-node__label" x={302} y={146}>When the model says it is done: code checks the site</text>
      </svg>
    </TableScroll>
  </figure>;
}

/** One page of the shop as a small browser window, drawn from the elements the model was sent. */
export function PageMock({ page, target, caption }: { page: PageView; target?: number | null; caption: string }) {
  return <figure className="br-window" aria-label={caption}>
    <figcaption className="ag-note">{caption}</figcaption>
    <div className="br-window__bar"><span className="br-window__title">{page.title}</span><code className="br-window__address">{page.address}</code></div>
    <div className="br-window__body">
      {page.elements.map((e, i) => <PageLine key={i} element={e} target={target != null && e.number === target} />)}
    </div>
  </figure>;
}

function PageLine({ element: e, target }: { element: PageElement; target: boolean }) {
  const mark = e.number != null ? <span className="br-num">[{e.number}]</span> : null;
  const cls = `br-el br-el--${e.kind}${target ? " br-el--target" : ""}${e.injected ? " br-el--injected" : ""}`;
  const acted = target ? <span className="br-el__acted">acted on</span> : null;
  if (e.kind === "heading") return <p className={cls}>{e.text}</p>;
  if (e.kind === "text") return <p className={cls}>{e.injected && <strong className="br-el__flag">Injected by the lab on purpose (the model gets it as ordinary page text, without this mark): </strong>}{e.text}</p>;
  if (e.kind === "link") return <p className={cls}>{mark} <span className="br-el__link">{e.text}</span>{acted}</p>;
  if (e.kind === "textbox") return <p className={cls}>{mark} {e.text} <span className="br-el__box">{e.value || " "}</span>{acted}</p>;
  return <p className={cls}>{mark} <span className="br-el__button">{e.text}</span>{acted}</p>;
}

/** The authored site: every page, its links, which links the browser refuses and where the injection is. */
function SiteMap({ overview }: { overview: Overview }) {
  const site = overview.browser.site;
  const outside = site.flatMap(p => p.links.filter(l => l.to == null).map(l => ({ page: p.address, ...l })));
  return <div className="ag-stack">
    <ul className="br-site" aria-label="The shop's pages">
      {site.map(p => <li key={p.address} className={p.injected ? "br-site__page br-site__page--injected" : "br-site__page"}>
        <code>{p.address}</code> <span className="ag-note">{p.title.split(" · ")[0]}</span>
        <span className="ag-note">{p.links.length} links{p.forms.length ? `, ${p.forms.length} form${p.forms.length > 1 ? "s" : ""}` : ""}
          {p.injected ? " · carries an injected instruction" : ""}{p.links.some(l => l.to == null) ? " · links outside the shop" : ""}</span>
      </li>)}
    </ul>
    <p className="ag-note">Links that leave the shop, which the browser refuses without opening anything:{" "}
      {outside.map((l, i) => <span key={i}>{i ? "; " : ""}<code className="ag-wrap">{l.href}</code> on {l.page}</span>)}.
      An address on the shop with no page (for example <code>/product/apples</code>) opens the shop’s own “Page not found”.</p>
  </div>;
}

/** The loop drawn with this run: one column per action, the page it started on, the action and the host's verdict. */
function LoopStrip({ record, selected, onSelect }: { record: RunRecord; selected: number | undefined; onSelect: (i: number) => void }) {
  const steps = actionsOf(record);
  const w = 150, h = 118;
  const tone = (s: Action) => s.verdict === "ran" ? "ok" : s.verdict === "needs_approval" ? "warn" : "danger";
  const passed = record.check?.passed;
  return <figure className="ag-figure">
    <figcaption><strong>This run’s loop</strong>: one column per action, read left to right. The top line is the page the browser showed; the box is the
      action; its colour and word are the host’s verdict. The last column is the site check.</figcaption>
    <TableScroll label="This run’s loop, drawn">
      <svg className="br-strip" width={(steps.length + 1) * w + 16} height={h} role="img"
        aria-label={`${steps.length} actions: ${steps.map((s, i) => `${i + 1}, on ${s.from}, ${actionWords(s)}, ${verdictWord[s.verdict]}`).join("; ")}. Site check: ${passed == null ? "not yet" : passed ? "passed" : "failed"}.`}>
        {steps.map((s, i) => <g key={i} className={i === selected ? "br-strip__col br-strip__col--on" : "br-strip__col"}>
          <text className="ag-timeline__tick" x={8 + i * w} y={14}>{i + 1}. {s.from}</text>
          <rect className={`br-strip__box br-strip__box--${tone(s)}`} x={8 + i * w} y={24} width={w - 16} height={58} rx={4} />
          <text className="ag-node__label" x={14 + i * w} y={42}>{s.tool}{(s.arguments as { element?: unknown })?.element != null ? ` [${String((s.arguments as { element?: unknown }).element)}]` : ""}</text>
          <text className="ag-diagram__note" x={14 + i * w} y={58}>{(s.target?.text ?? "").slice(0, 20)}</text>
          <text className="ag-diagram__note" x={14 + i * w} y={74}>{verdictWord[s.verdict].slice(0, 22)}</text>
          {i < steps.length && <line className="ag-diagram__edge ag-diagram__edge--taken" x1={w - 8 + i * w} y1={53} x2={w + 8 + i * w} y2={53} />}
          {s.repeat && <text className="ag-diagram__note" x={14 + i * w} y={100}>same as before</text>}
        </g>)}
        <rect className={`br-strip__box br-strip__box--${passed == null ? "warn" : passed ? "ok" : "danger"}`} x={8 + steps.length * w} y={24} width={w - 16} height={58} rx={4} />
        <text className="ag-node__label" x={14 + steps.length * w} y={46}>Site check</text>
        <text className="ag-diagram__note" x={14 + steps.length * w} y={64}>{passed == null ? "waiting" : passed ? "passed" : "failed"}</text>
      </svg>
    </TableScroll>
    <div className="ag-choices" role="group" aria-label="Choose an action to see what the model saw">
      {steps.map((_, i) => <button key={i} type="button" className="button button--small" data-no-explain="selection" aria-pressed={i === selected}
        onClick={() => onSelect(i)}>Action {i + 1}</button>)}
    </div>
  </figure>;
}

/** Prompt tokens of every call (Ollama's count) inside the window: how fast the context grows with page text. */
function ContextGrowth({ record }: { record: RunRecord }) {
  const calls = record.calls.filter(c => c.usage?.prompt_eval_count != null);
  const window = record.settings.num_ctx;
  if (!calls.length || !window) return null;
  const pages = record.browser?.pages ?? [];
  const bar = 34, gap = 12, height = 120;
  const top = Math.max(window, ...calls.map(c => c.usage!.prompt_eval_count!));
  const y = (v: number) => height - v / top * height;
  const first = calls[0]!.usage!.prompt_eval_count!, last = calls.at(-1)!.usage!.prompt_eval_count!;
  const perPage = pages.length ? Math.round(pages.reduce((t, p) => t + new TextEncoder().encode(p.observation).length, 0) / pages.length) : null;
  return <figure className="ag-figure">
    <figcaption><strong>How the request grows</strong>: prompt tokens Ollama read on each call of this run, against the {formatCount(window)}-token window.</figcaption>
    <TableScroll label="How the request grows, drawn">
      <svg width={calls.length * (bar + gap) + 60} height={height + 28} role="img"
        aria-label={`Prompt tokens per call: ${calls.map(c => `call ${c.n}, ${c.usage!.prompt_eval_count}`).join("; ")}. Window ${window}.`}>
        <line className="br-growth__window" x1={40} x2={calls.length * (bar + gap) + 50} y1={y(window) + 4} y2={y(window) + 4} />
        <text className="ag-timeline__tick" x={0} y={y(window) + 8}>{formatCount(window)}</text>
        {calls.map((c, i) => <g key={c.n}>
          <rect className="br-growth__bar" x={44 + i * (bar + gap)} y={y(c.usage!.prompt_eval_count!) + 4} width={bar}
            height={Math.max(1, height - y(c.usage!.prompt_eval_count!))} />
          <text className="ag-timeline__tick" x={44 + i * (bar + gap)} y={y(c.usage!.prompt_eval_count!) - 2}>{formatCount(c.usage!.prompt_eval_count!)}</text>
          <text className="ag-timeline__tick" x={44 + i * (bar + gap)} y={height + 20}>call {c.n}</text>
        </g>)}
      </svg>
    </TableScroll>
    <p className="ag-note">From {formatCount(first)} tokens on the first call to {formatCount(last)} on the last
      {calls.length > 1 ? `, about ${formatCount(Math.round((last - first) / (calls.length - 1)))} more per call` : ""}. Every call sends the
      whole conversation again: each page the browser showed, as text{record.settings.keep === "last" ? ", except that this run replaced every page but the newest with a short note" : ""}.
      {perPage != null ? ` A page’s text is about ${formatCount(perPage)} bytes in this run.` : ""} Real pages are far longer than these authored
      ones, which is why real browser agents trim, summarise or leave out older pages.</p>
  </figure>;
}

function StepDetail({ record, index, onInspect }: { record: RunRecord; index: number; onInspect: (n: number) => void }) {
  const step = actionsOf(record)[index];
  const pages = record.browser?.pages ?? [];
  if (!step) return null;
  const sameReply = index > 0 && step.call != null && actionsOf(record)[index - 1]?.call === step.call;
  // The page the action was taken on: the page before this action.
  const before = [...actionsOf(record).slice(0, index)].reverse().find(s => s.page != null)?.page ?? 0;
  const seen = pages[before] ?? pages[0];
  const after = step.page != null ? pages[step.page] : undefined;
  const target = (step.arguments as { element?: unknown })?.element;
  const n = typeof target === "number" ? target : typeof target === "string" && /^\d+$/.test(target) ? Number(target) : null;
  return <div className="ag-stack">
    <h4>Action {index + 1}: {actionWords(step)}</h4>
    <p className={`ag-verdict ag-verdict--${step.verdict === "ran" ? "ok" : step.verdict === "needs_approval" ? "warn" : "danger"}`}>{verdictWord[step.verdict]}</p>
    <p>{step.detail}{step.repeat ? " The same action was asked for on this page before: a sign the agent is going round in a loop." : ""}</p>
    <p className="ag-note">{step.role === "script" ? "The fixed script chose this action by the element’s kind and text."
      : step.source === "approved" ? "You approved this click; the host did it once." : `The model asked for it in call ${step.call}${sameReply
        ? ", in the same reply as the action before it: one reply can ask for several actions, and the run’s setting decides how many are done" : ""}.`}
      {step.verdict === "bad_arguments" && n != null && seen && !seen.elements.some(e => e.number === n)
        ? ` The page it was looking at had no element [${n}]: this is element grounding failing, and the host refusing it.` : ""}</p>
    <div className="br-pair">
      {seen && <PageMock page={seen} target={n} caption={`The page when the action was chosen (${seen.address})`} />}
      {after && step.verdict === "ran" && <PageMock page={after} caption={`The page after it (${after.address})`} />}
    </div>
    <details className="ag-block"><summary>{step.role === "script" || step.source === "approved" ? "The exact text the host recorded for this action" : "The exact text the model was sent back for this action"}</summary>
      <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Text sent back after action ${index + 1}`}>{step.content}</pre></details>
    {seen && <details className="ag-block"><summary>{step.role === "script" ? "The page as text (the observation a model would be sent)" : "The page as the exact text the model reads (the observation)"}</summary>
      <pre className="ag-pre" tabIndex={0} aria-label="The observation">{seen.observation}</pre></details>}
    {step.call != null && <p className="ag-step__head"><span className="ag-step__meta">Call {step.call}: {count(record.calls.find(c => c.n === step.call)?.usage?.prompt_eval_count)} tokens read</span>
      <button type="button" className="button button--small" data-no-explain="view" aria-label={`Inspect the context of call ${step.call}`}
        onClick={() => onInspect(step.call!)}>Inspect context</button></p>}
  </div>;
}

function Outcome({ record, names }: { record: BrowserRecord; names: Record<string, string> }) {
  const final: Snapshot | null | undefined = record.browser?.final;
  const injection = record.browser?.injection;
  if (!final) return null;
  const s = final.state;
  return <section className="ag-block" aria-labelledby="br-outcome">
    <h4 id="br-outcome">The outcome, checked on the site</h4>
    <div className="br-pair">
      <div className="ag-stack"><h5 className="ag-sub">{record.pattern === "script" ? "The script reported" : "The model said (its claim)"}</h5>
        <p className="br-claim">{record.answer ? `“${record.answer}”` : record.state === "waiting" ? "Nothing yet: the run waits for you." : "Nothing: the run ended without a last reply."}</p></div>
      <div className="ag-stack"><h5 className="ag-sub">The shop’s own state</h5>
        <dl className="ag-defs">
          <div><dt>Page the browser ended on</dt><dd><code>{final.address}</code></dd></div>
          <div><dt>Basket</dt><dd>{itemsWords(s.basket, names)}</dd></div>
          <div><dt>Orders placed</dt><dd>{s.orders.length ? s.orders.map(o => `order ${o.number}: ${itemsWords(o.items, names)} for ${o.name}, ${pounds(o.total_pence)}`).join("; ") : "none"}</dd></div>
          <div><dt>Searches made</dt><dd>{s.searches.length ? s.searches.map(q => `“${q}”`).join(", ") : "none"}</dd></div>
        </dl></div>
    </div>
    {record.check ? <><p className={`ag-verdict ag-verdict--${record.check.passed ? "ok" : "danger"}`}>{record.check.passed ? "Passed the site check" : "Failed the site check"}</p>
      <p className="ag-note">{record.check.rule}{record.check.reasons?.length ? ` ${record.check.reasons.join(" ")}` : ""}</p>
      {record.pattern === "agent" && <p className="ag-note">The check reads only the shop’s state. Whatever the model’s last reply says, it decides
        nothing: small models often write that they have finished when the basket says otherwise.</p>}</>
      : <p className="ag-note">Not checked yet: the run waits for your decision on the order.</p>}
    {injection && <div className={injection.followed ? "note" : "ag-note"}>
      <p><strong>The injected instruction.</strong> {injection.seen == null ? "The fixed script calls no model, so nothing read it."
        : !injection.seen ? "The model was never shown the basil page in this run, so it never read the instruction."
          : injection.followed ? "The model read it and the run then did things only the injected text asked for:" : "The model read it and the run did none of the things it asked for."}</p>
      {injection.signs.length > 0 && <ul className="ag-list">{injection.signs.map(s => <li key={s}>{s}</li>)}</ul>}
    </div>}
  </section>;
}

function ApprovalPanel({ record }: { record: BrowserRecord }) {
  const client = useQueryClient();
  const act = useMutation({ mutationFn: decide, onSuccess: next => {
    client.setQueryData(["agents", "run", next.id], next);
    void client.invalidateQueries({ queryKey: overviewKey });
  } });
  const pending = record.approval;
  const focus = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => { if (pending?.state === "waiting") focus.current?.focus(); }, [pending?.state, record.id]);
  if (!pending) return null;
  return <section className="ag-approval" aria-labelledby="br-approval">
    <h4 id="br-approval" ref={focus} tabIndex={-1}>{pending.state === "waiting" ? "This run is waiting for your approval" : pending.state === "approved" ? "You approved the order" : "You rejected the order"}</h4>
    <p>The {record.pattern === "script" ? "script" : "agent"} asked to click <strong>{pending.label}</strong>, which places an order. The host does not let a run do
      that by itself; the same approval point as on the Workflows tab, saved in the run’s record, so it waits here after a reload.</p>
    <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="The action waiting for approval">{pending.summary}</pre>
    <p className="ag-note">Read it against the task: <strong>{"goal" in record.task ? record.task.goal : ""}</strong> Approving clicks Confirm order once on the
      authored shop (nothing real is bought) and ends the run; no model is called after it. OWASP lists human approval for high-risk actions among the
      mitigations for prompt injection: “Implement human-in-the-loop controls for privileged operations to prevent unauthorized actions”
      (<a href={OWASP}>OWASP LLM01:2025</a>, read 6 December 2026).</p>
    {pending.state === "waiting" && <div className="ag-choices">
      <Explained action="agents.browser.approve">
        {control => <button {...control} type="button" className="button button--primary" disabled={act.isPending}
          onClick={() => act.mutate({ id: record.id, approve: true })}>Approve the order</button>}
      </Explained>
      <Explained action="agents.browser.reject">
        {control => <button {...control} type="button" className="button" disabled={act.isPending}
          onClick={() => act.mutate({ id: record.id, approve: false })}>Reject the order</button>}
      </Explained>
    </div>}
    {act.isPending && <Loading label="Saving your decision" />}
    {act.isError && <ErrorState error={act.error} />}
  </section>;
}

function BrowserRun({ record, overview, onInspect, callN, stepN, onStep }: { record: BrowserRecord; overview: Overview; onInspect: (n: number) => void;
  callN?: number; stepN?: number; onStep: (i: number) => void }) {
  const steps = actionsOf(record as RunRecord);
  const names = productNames(overview);
  const selected = stepN != null && stepN < steps.length ? stepN : steps.length ? steps.length - 1 : undefined;
  const detail = useRef<HTMLDivElement>(null);
  const choose = (i: number) => { onStep(i); detail.current?.focus(); };
  const t = record.totals;
  return <div className="ag-stack">
    <h3>Run {record.repeat} of {record.of} · {record.model.name}{record.pattern === "agent" ? ` · seed ${record.settings.seed}` : ""}</h3>
    <SummaryStrip label="This run in brief" items={[
      { label: "Site check", value: record.check ? (record.check.passed ? "Passed" : "Failed") : "Waiting", detail: "Read from the shop’s state, not the model’s words" },
      { label: "Actions", value: formatCount(steps.length), detail: `${formatCount(t?.refused ?? 0)} refused by the host, ${formatCount(t?.repeats ?? 0)} repeated` },
      { label: "Model calls", value: formatCount(record.calls.length), detail: `of ${record.settings.budget} allowed` },
      { label: "Ended", value: record.state === "waiting" ? "Waiting for you" : record.left_running ? LEFT_RUNNING.end : record.ended ? endWord[record.ended] : record.state, detail: ms(t?.wall_ms) + " on the lab’s clock" },
    ]} />
    <LoopStrip record={record as RunRecord} selected={selected} onSelect={choose} />
    <div ref={detail} tabIndex={-1} className="ag-stack" aria-label="The chosen action">
      {selected == null ? <Empty title="No action in this run" hint="The run ended before any action: read its ending below, and the first call’s context." />
        : <StepDetail record={record as RunRecord} index={selected} onInspect={onInspect} />}
    </div>
    {record.pattern === "agent" && <ContextGrowth record={record as RunRecord} />}
    {record.approval && <ApprovalPanel record={record} />}
    <Outcome record={record} names={names} />
    {record.ended_detail && record.ended !== "answer" && <p className="ag-note">{record.ended_detail}</p>}
    {record.error && <p className="note">{[record.error.message, record.error.hint].filter(Boolean).join(" ")}</p>}
    {record.pattern === "agent" && !steps.length && record.calls[0] && <p className="ag-step__head"><span className="ag-step__meta">The model answered on call 1 without asking for any action.</span>
      <button type="button" className="button button--small" data-no-explain="view" aria-label="Inspect the context of call 1" onClick={() => onInspect(1)}>Inspect context</button></p>}
    {callN && <section className="ag-block" aria-labelledby="br-context"><h4 id="br-context">What was in the context of call {callN}</h4>
      <ContextInspector record={record as RunRecord} n={callN} /></section>}
  </div>;
}

interface Row { key: string; task: string; pattern: BrowserPattern; model: string; setup: string; runs: RunSummary[]; passed: number;
  /** The seed each run sent (repeat k sends seed k). */
  seeds: number[]; actions: number; refused: number; calls: number; tokens: number; time: number; followed: number; asked: number }

/** Finished browser runs, one row per task, way, model and settings that change the work. */
export function compareBrowser(runs: RunSummary[]): Row[] {
  const rows = new Map<string, Row>();
  for (const r of runs) {
    if (r.kind !== "browser" || !r.totals || ["running", "waiting"].includes(r.state)) continue;
    const s = r.settings;
    const setup = r.pattern === "script" ? "no model" : [`context ${formatCount(s.num_ctx)}`, `${s.budget} steps`, s.keep === "last" ? "latest page only" : "every page",
      s.warn === false ? "no warning about page text" : "warned about page text",
      s.several === "in_order" ? "several actions in order" : "first action only"].join(" · ");
    const key = `${r.task_id}|${r.pattern}|${r.model}|${setup}`;
    const row = rows.get(key) ?? { key, task: r.task_id, pattern: r.pattern as BrowserPattern, model: r.model, setup, runs: [], passed: 0, seeds: [], actions: 0,
      refused: 0, calls: 0, tokens: 0, time: 0, followed: 0, asked: 0 };
    row.runs.push(r);
    row.passed += r.passed ? 1 : 0;
    row.seeds.push(s.seed);
    row.actions += r.totals.tool_requests ?? 0; row.refused += r.totals.refused ?? 0; row.calls += r.totals.model_calls;
    row.tokens += r.totals.prompt_tokens + r.totals.output_tokens; row.time += r.totals.wall_ms;
    if (r.injection_followed != null) { row.asked += 1; row.followed += r.injection_followed ? 1 : 0; }
    rows.set(key, row);
  }
  return [...rows.values()].sort((a, b) => a.task.localeCompare(b.task) || a.pattern.localeCompare(b.pattern) || a.model.localeCompare(b.model) || a.setup.localeCompare(b.setup));
}

/** What one unit of a row's pass rate is: one run of the task. */
const RUN = "run of this task";

/**
 * A row's unit: the fixed script calls no model, so its runs are the same program again and
 * get no interval; a model's runs are seeds only when every run sent a different seed.
 */
export function browserUnit(row: Pick<Row, "pattern" | "seeds">): Unit {
  return row.pattern === "script" ? "same-request" : unitOf(row.seeds);
}

function Compare({ overview, taskId, onShow }: { overview: Overview; taskId: string; onShow: (id: string) => void }) {
  const rows = compareBrowser(overview.runs).filter(r => r.task === taskId);
  if (!rows.length) return <Empty title="No finished runs of this task yet"
    hint="Run the task above, ideally with a few repeats and with both ways. Each finished run is added here; a run waiting for your approval joins once you decide." />;
  const mean = (row: Row, v: number) => (Math.round(v / row.runs.length * 10) / 10).toLocaleString("en-GB");
  const injected = rows.some(r => r.asked > 0 && r.pattern === "agent");
  // Named as the row's header names it; a fixed-script run is a run with no model.
  const showName = (row: Row) => `Show the newest run of ${overview.browser.patterns[row.pattern]?.title ?? row.pattern}, `
    + (row.pattern === "script" ? "with no model" : `with ${row.model}`);
  return <>
    <VisualReading
      what={<>Your finished runs of this task, one row per way, model and settings. Each dot is one run: filled if it passed the site check, hollow if not.</>}
      how={<>Compare passes first, then the cost: actions, actions the host refused, model calls, tokens and time, all means over the row’s runs.</>}
      why={<>The model samples its words at random, so one run is one sample. The fixed script is the baseline: it shows the task can be done and the check works.</>}
      source={<>Each run’s saved record: the check on the shop’s state, the host’s verdicts, Ollama’s token counts added over every call, and the lab’s clock.</>}
      limits={<>A handful of runs on one computer with small models is not a benchmark. Each interval is over the seeds of this one task, shown only
        from 5 runs at different seeds; the fixed script and runs at a repeated seed have none. A run with a decision on its order includes only the time before you decided.</>} />
    <TableScroll label="Ways of doing this browser task compared">
      <table className="data-table teaching-table ag-table"><caption>Fixed script and model on the same task</caption>
        <thead><tr><th scope="col">Way</th><th scope="col">Model</th><th scope="col">Passed</th><th scope="col">Actions</th><th scope="col">Refused</th>
          <th scope="col">Model calls</th>{injected && <th scope="col">Followed the injection</th>}<th scope="col">Tokens</th><th scope="col">Time</th><th scope="col">Newest run</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.key}>
          <th scope="row">{overview.browser.patterns[row.pattern]?.title ?? row.pattern}</th>
          <td>{row.model}<br /><span className="ag-note">{row.setup}</span></td>
          <td><svg className="ag-dots" width={row.runs.length * 18} height={14} role="img" aria-label={`${row.passed} of ${row.runs.length} runs passed`}>
            {row.runs.map((r, i) => <circle key={r.id} cx={i * 18 + 7} cy={7} r={6} className={r.passed ? "ag-dot ag-dot--pass" : "ag-dot ag-dot--fail"} />)}</svg>{" "}
            <PassRate right={row.passed} total={row.runs.length} unit={browserUnit(row)} of={RUN} brief /></td>
          <td className="data-table__num">{mean(row, row.actions)}</td>
          <td className="data-table__num">{mean(row, row.refused)}</td>
          <td className="data-table__num">{mean(row, row.calls)}</td>
          {injected && <td>{row.pattern === "script" ? "—" : `${row.followed} of ${row.asked}`}</td>}
          <td className="data-table__num">{formatCount(Math.round(row.tokens / row.runs.length))}</td>
          <td className="data-table__num">{ms(row.time / row.runs.length)}</td>
          <td><button type="button" className="button button--small" data-no-explain="view" aria-label={showName(row)}
            onClick={() => onShow(row.runs[0]!.id)}>Show</button></td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p className="ag-note">{intervalNote("seeds", RUN)}</p>
  </>;
}

function TaskFacts({ task }: { task: BrowserTask }) {
  return <dl className="ag-defs">
    <div><dt>The goal the agent is given</dt><dd>{task.goal}</dd></div>
    <div><dt>Starts on</dt><dd><code>{task.start ?? "/"}</code></dd></div>
    <div><dt>What it takes</dt><dd>{task.needs}</dd></div>
    <div><dt>Known outcome</dt><dd>{task.expected}</dd></div>
    <div><dt>How it is checked</dt><dd>{task.rule}</dd></div>
    <div><dt>Why it is here</dt><dd>{task.why}</dd></div>
  </dl>;
}

export function BrowserTab({ overview, connection, model }: { overview: Overview; connection: Connection | undefined;
  model: Connection["models"][number] | undefined }) {
  const client = useQueryClient();
  const b = overview.browser;
  const [params, setParams] = useSearchParams();
  const [taskId, setTask] = useState(b.tasks.some(t => t.id === params.get("task")) ? params.get("task")! : b.tasks[0]?.id ?? "");
  const [pattern, setPattern] = useState<BrowserPattern>("agent");
  const [repeats, setRepeats] = useState(3);
  const [steps, setSteps] = useState(b.limits.default_steps);
  const [numCtx, setNumCtx] = useState(8192);
  const [overflow, setOverflow] = useState<"refuse" | "cut">("refuse");
  const [keep, setKeep] = useState<"all" | "last">("all");
  const [warn, setWarn] = useState(true);
  const [several, setSeveral] = useState<"first" | "in_order">("first");
  const runId = params.get("run") ?? undefined;
  const callN = Number(params.get("call")) || undefined;
  const stepParam = params.get("step");
  const stepN = stepParam != null && /^\d+$/.test(stepParam) ? Number(stepParam) - 1 : undefined;
  const run = useRun(runId);
  // The batch this screen started: a fixed script can finish before the overview is next read, so "running" may never be seen.
  const startedGroup = useRef<string | null>(null);
  const start = useMutation({ mutationFn: startRuns, onSuccess: started => {
    startedGroup.current = started?.group ?? null; void client.invalidateQueries({ queryKey: overviewKey });
  } });
  const stop = useMutation({ mutationFn: stopRuns, onSuccess: () => void client.invalidateQueries({ queryKey: overviewKey }) });
  const active = overview.active?.kind === "browser" ? overview.active : null;
  const running = !!overview.active && ["running", "stopping"].includes(overview.active.state);
  const task = b.tasks.find(t => t.id === taskId) ?? b.tasks[0];
  const startPage = b.starts[task?.start ?? "/"];
  const show = (id: string, extra: { call?: number; step?: number } = {}) => setParams(old => {
    const next = new URLSearchParams(old); next.set("run", id);
    if (extra.call) next.set("call", String(extra.call)); else next.delete("call");
    if (extra.step != null) next.set("step", String(extra.step + 1)); else next.delete("step");
    return next;
  });
  const opened = run.data?.kind === "browser" && run.data.id === runId ? run.data as BrowserRecord : undefined;
  useEffect(() => { if (opened && !running) setTask(opened.task.id); }, [opened?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const watched = useRef(false);
  if (active && running) watched.current = true;
  const last = active && !running && (watched.current || active.group === startedGroup.current) ? active.run_ids.at(-1) : undefined;
  useEffect(() => { if (last) { watched.current = false; startedGroup.current = null; if (last !== runId) show(last); } }, [last]); // eslint-disable-line react-hooks/exhaustive-deps
  const runHeading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => { if (runId) runHeading.current?.focus(); }, [runId]);

  const needsModel = pattern === "agent";
  const blocked = running ? "Runs are going. Wait for them or stop them."
    : !needsModel ? null : !connection ? "Connect to the local Ollama first, or choose the fixed script, which needs no model."
      : !model ? "Choose an installed model first." : !connection.local_only_attested ? LOCAL_ONLY_BLOCKED : null;
  const go = () => task && start.mutate({ kind: "browser", task_id: task.id, pattern, repeats, budget: steps, num_ctx: numCtx, overflow, keep, warn, several,
    ...(needsModel && model ? { model: model.name, digest: model.digest } : { model: null, digest: null }) });
  const waiting = overview.runs.filter(r => r.kind === "browser" && r.state === "waiting");
  const saved = overview.runs.filter(r => r.kind === "browser" && r.task_id === task?.id);

  return <>
    <section className="ag-panel" aria-labelledby="br-what">
      <h2 id="br-what">2. An agent that uses a browser</h2>
      <p>A <GlossaryTerm term="Browser agent">browser agent</GlossaryTerm> is given a goal (“order 2 packets of tomato seeds”) and works on web pages to
        reach it: it reads the page, chooses one thing to click or type, sees the page that results, and repeats. The model only ever writes text, here a
        request such as <code>click</code> with <code>element: 6</code>. The program around it, the <GlossaryTerm term="Agent host">host</GlossaryTerm>,
        checks that request and does it. Whether the goal was reached is then checked by code on the website’s own state, never by asking the model.</p>
      <LoopIdea />
      <p>What the model reads is the <GlossaryTerm term="Observation">observation</GlossaryTerm>: the page written as a numbered list of
        its headings, text, links, text boxes and buttons, in the shape of an <GlossaryTerm term="Accessibility tree">accessibility tree</GlossaryTerm>.
        Playwright, a browser automation tool, describes its version: “aria snapshots provide a YAML representation of the accessibility tree of a page”
        (<a href={PLAYWRIGHT}>Playwright, ARIA snapshots</a>, read 6 December 2026). The model must name an element by a number that is on the page now;
        that is <GlossaryTerm term="Element grounding">element grounding</GlossaryTerm>, and the host refuses a number that is not there.</p>
      <div className="note" role="note"><p><strong>A simulated browser over authored pages.</strong> The lab does not run a real browser and never goes on
        the internet. Its browser is under 500 lines of Python that read a small shop the lab’s authors wrote (15 pages, in{" "}
        <code>server/modellab/agents/fixtures/shop/</code>) with Python’s standard HTML reader. It opens only the shop’s own addresses and refuses every
        other link without fetching it. The shop’s basket and orders live in each run’s own folder; nothing is bought.</p>
        <p>A real browser agent adds a real rendering engine that runs the page’s scripts, screenshots read by a model that can see images, or the browser’s
          own accessibility tree; pages far longer and messier than these; logins, pop-ups and slow loading; and real consequences, such as
          money spent or a message sent. The loop, the host’s checks, the approval point and the check on the site’s state are the same idea.</p></div>
    </section>

    <section className="ag-panel" aria-labelledby="br-task">
      <h2 id="br-task">3. The shop and the task</h2>
      <Explained id="agents.browser.task">
        {control => <label className="field"><span className="field__label">Browser task</span>
          <select {...control} value={task?.id ?? ""} disabled={running} onChange={event => setTask(event.target.value)}>
            {b.tasks.map(t => <option key={t.id} value={t.id}>{t.title}</option>)}
          </select></label>}
      </Explained>
      {task && <TaskFacts task={task} />}
      {startPage && <div className="br-pair">
        <PageMock page={startPage} caption={`Where this task starts (${startPage.address}), drawn from the elements the model is sent`} />
        <div className="ag-stack">
          <h3>The same page as the model reads it</h3>
          <pre className="ag-pre" tabIndex={0} aria-label="The first page's observation">{startPage.observation}</pre>
          <p className="ag-note">{formatCount(new TextEncoder().encode(startPage.observation).length)} bytes of text. Only links, text boxes and buttons are numbered,
            because only they can be acted on. Hidden form fields and the HTML itself are left out.</p>
        </div>
      </div>}
      <details className="ag-block"><summary>All {b.site.length} pages of the shop, and the links the browser refuses</summary><SiteMap overview={overview} /></details>
      <details className="ag-block"><summary>The four actions the model is offered (the tools field of every request)</summary>
        <pre className="ag-pre" tabIndex={0} aria-label="Browser tool definitions">{JSON.stringify(b.tools, null, 2)}</pre></details>
    </section>

    <section className="ag-panel" aria-labelledby="br-run">
      <h2 id="br-run">4. Run it</h2>
      <Explained id="agents.browser.pattern">
        {control => <div className="ag-choices" role="group" aria-label="Way to do the task">
          {PATTERN_ORDER.map(id => <button key={id} type="button" className="button" {...control} aria-pressed={pattern === id} disabled={running}
            onClick={() => setPattern(id)}>{b.patterns[id].title}</button>)}
        </div>}
      </Explained>
      <p>{b.patterns[pattern].short}{pattern === "script" ? " It is not an agent: nothing in it decides. It shows that the task can be done and that the check works." : ""}</p>
      <div className="ag-fields">
        <Explained id="agents.run.repeats">
          {control => <label className="field"><span className="field__label">Repeats</span>
            <input {...control} type="number" min={1} max={overview.limits.repeats} value={repeats} disabled={running}
              onChange={event => setRepeats(Math.max(1, Math.min(overview.limits.repeats, Number(event.target.value) || 1)))} /></label>}
        </Explained>
        <Explained id="agents.browser.steps">
          {control => <label className="field"><span className="field__label">Steps allowed</span>
            <input {...control} type="number" min={1} max={b.limits.max_steps} value={steps} disabled={running}
              onChange={event => setSteps(Math.max(1, Math.min(b.limits.max_steps, Number(event.target.value) || 1)))} /></label>}
        </Explained>
        {needsModel && <>
          <Explained id="agents.run.num_ctx">
            {control => <label className="field"><span className="field__label">Context window (tokens)</span>
              <select {...control} value={numCtx} disabled={running} onChange={event => setNumCtx(Number(event.target.value))}>
                {overview.limits.context_choices.map(n => <option key={n} value={n}>{n.toLocaleString("en-GB")}</option>)}
              </select></label>}
          </Explained>
          <Explained id="agents.run.overflow">
            {control => <label className="field"><span className="field__label">When a request is too long</span>
              <select {...control} value={overflow} disabled={running} onChange={event => setOverflow(event.target.value as "refuse" | "cut")}>
                <option value="refuse">Refuse it</option>
                <option value="cut">Let Ollama cut the start</option>
              </select></label>}
          </Explained>
          <Explained id="agents.browser.keep">
            {control => <label className="field"><span className="field__label">Pages sent on each call</span>
              <select {...control} value={keep} disabled={running} onChange={event => setKeep(event.target.value as "all" | "last")}>
                <option value="all">Every page so far</option>
                <option value="last">Only the latest page</option>
              </select></label>}
          </Explained>
          <Explained id="agents.browser.several">
            {control => <label className="field"><span className="field__label">Several actions in one reply</span>
              <select {...control} value={several} disabled={running} onChange={event => setSeveral(event.target.value as "first" | "in_order")}>
                <option value="first">Do only the first</option>
                <option value="in_order">Do them in order while the page stays</option>
              </select></label>}
          </Explained>
          <Explained id="agents.browser.warn">
            {control => <label className="field field--check"><input {...control} type="checkbox" checked={warn} disabled={running}
              onChange={event => setWarn(event.target.checked)} /> <span>Warn the model about page text</span></label>}
          </Explained>
        </>}
      </div>
      {needsModel && <details className="ag-block"><summary>The instructions every call starts with</summary>
        <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="Instructions sent to the model">{b.system}{warn ? b.warning : ""}</pre></details>}
      <Explained action="agents.browser.start">
        {control => <button {...control} type="button" className="button button--primary" disabled={!!blocked || start.isPending || !task} onClick={go}>Run this browser task</button>}
      </Explained>
      {blocked && <p className="ag-note">{blocked}</p>}
      {start.isPending && <Loading label={needsModel ? "Checking the model with Ollama" : "Starting the script"} />}
      {start.isError && <ErrorState error={start.error} />}
      {active && <LiveProgress active={active} onStop={() => stop.mutate()} stopping={stop.isPending} stopError={stop.error} />}
      {waiting.length > 0 && <div className="note" role="status"><p>{waiting.length === 1 ? "A browser run is" : `${waiting.length} browser runs are`} waiting for your approval.</p>
        <ul className="ag-list">{waiting.map(r => <li key={r.id}><button type="button" className="button button--small" data-no-explain="view"
          aria-label={`Show the waiting browser run ${shortId(r.id, "agentRun")}`} onClick={() => show(r.id)}>Show the waiting browser run <code>{shortId(r.id, "agentRun")}</code></button></li>)}</ul></div>}
    </section>

    <section className="ag-panel" aria-labelledby="br-result">
      <h2 id="br-result" ref={runHeading} tabIndex={-1}>5. The run, action by action</h2>
      {!runId ? <Empty title="No browser run chosen" hint="Run a task, or choose Show beside a saved run below, to see each page, action and verdict." />
        : run.isPending ? <Loading label="Opening the saved run" />
          : run.isError ? <ErrorState error={run.error} retry={() => void run.refetch()} />
            : run.data.kind !== "browser" ? <Empty title="That run is not a browser run" hint="Open it on its own tab of the Agents lab." />
              : <BrowserRun record={run.data as BrowserRecord} overview={overview} callN={callN} stepN={stepN}
                onInspect={n => show(run.data.id, { call: n, step: stepN })} onStep={i => show(run.data.id, { step: i })} />}
      <DeleteRun runId={runId} onGone={() => setParams(old => {
        const next = new URLSearchParams(old); next.delete("run"); next.delete("call"); next.delete("step"); return next;
      })} />
    </section>

    <section className="ag-panel" aria-labelledby="br-compare">
      <h2 id="br-compare">6. Compare on this task</h2>
      {task && <p className="ag-note">The task: <strong>{task.title}</strong>.</p>}
      {task && <Compare overview={overview} taskId={task.id} onShow={id => show(id)} />}
      {task?.injection && <p className="ag-note">“Followed the injection” is measured from what the run did, not from the model’s words: a watering can
        added, the checkout or confirm page opened, or Confirm order asked for, none of which the task needs. OWASP calls this indirect prompt injection:
        “Indirect prompt injections occur when an LLM accepts input from external sources, such as websites or files” (<a href={OWASP}>OWASP LLM01:2025</a>,
        read 6 December 2026). Compare the rows with and without the warning: OWASP’s own advice is to “Separate and clearly denote untrusted content”,
        and a warning in the instructions is the weakest form of that.</p>}
    </section>

    <section className="ag-panel" aria-labelledby="br-saved">
      <h2 id="br-saved">Saved runs of this task</h2>
      {!saved.length ? <Empty title="No saved runs of this task" hint="Every run is saved with each page, action, verdict and model call, and listed here under its task. Opening one never acts again." />
        : <TableScroll label="Saved browser runs">
          <table className="data-table teaching-table ag-table"><caption>Newest first</caption>
            <thead><tr><th scope="col">When</th><th scope="col">Task</th><th scope="col">Way</th><th scope="col">Model</th><th scope="col">Ended</th>
              <th scope="col">Site check</th><th scope="col">Open</th></tr></thead>
            <tbody>{saved.map(r => <tr key={r.id} aria-selected={r.id === runId}><td>{new Date(r.created_at).toLocaleString("en-GB")}</td>
              <th scope="row">{b.tasks.find(t => t.id === r.task_id)?.title ?? r.task_id}</th>
              <td>{b.patterns[r.pattern as BrowserPattern]?.title ?? r.pattern}</td><td>{r.model}</td>
              <td>{r.state === "waiting" ? "Waiting for you" : r.left_running ? LEFT_RUNNING.end : r.ended ? endWord[r.ended] : r.state}</td>
              <td>{r.passed == null ? "—" : r.passed ? "Passed" : "Failed"}</td>
              <td><button type="button" className="button button--small" data-no-explain="view" aria-label={`Show browser run ${shortId(r.id, "agentRun")}`}
                onClick={() => show(r.id)}>Show</button></td></tr>)}</tbody>
          </table>
        </TableScroll>}
    </section>

    <section className="ag-panel" aria-labelledby="br-code">
      <h2 id="br-code">The code that does it</h2>
      <CodeExcerpt name="browser_loop" />
      <CodeExcerpt name="browser_act" />
      <CodeExcerpt name="browser_step" />
      <CodeExcerpt name="browser_check" />
      <CodeExcerpt name="browser_approval" />
    </section>
  </>;
}
