/**
 * The Map's Patterns tab: the common AI engineering patterns, each marked by what the lab
 * does with it (`patterns.ts`), with a card for the one chosen.
 *
 * The chosen pattern is kept in the address (`?view=patterns&pattern=<id>`), so a link
 * can open it. Choosing a row brings its card into view and moves focus to its heading.
 * The card's latest measurement is read from the lab's own saved records only
 * (`patternEvidence.ts`); opening it never starts work and never connects out.
 */

import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { BarList } from "../../components/BarList";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import { guideHref } from "../guides/guideSlugs";
import { latestQuery, NOTHING_SAVED, type EvidenceSource } from "./patternEvidence";
import { patterns, STATUS_LABELS, STATUS_MEANINGS, type Pattern, type PatternStatus } from "./patterns";

const STATUSES: PatternStatus[] = ["runs", "explained", "missing"];
type Filter = PatternStatus | "all";

/** Text with `code` marked as code, the way the guides write file and field names. */
function Prose({ text }: { text: string }) {
  return <>{text.split("`").map((part, index) => index % 2 ? <code key={index}>{part}</code> : part)}</>;
}

function StatusMark({ status }: { status: PatternStatus }) {
  return <span className={`pattern-status pattern-status--${status}`}>
    <span className="pattern-status__dot" aria-hidden="true" />{STATUS_LABELS[status]}
  </span>;
}

/** How many patterns have each status: the inventory itself, read from `patterns.ts`. */
function Coverage() {
  const counts = STATUSES.map(status => ({ status, count: patterns.filter(p => p.status === status).length }));
  const runs = counts[0]!.count;
  const needing = patterns.filter(p => p.status === "runs" && p.needs).length;
  return <figure className="patterns-coverage" aria-labelledby="patterns-coverage-title">
    <figcaption id="patterns-coverage-title"><h2>What the lab covers</h2></figcaption>
    <BarList label="Patterns by status" max={patterns.length}
      items={counts.map(({ status, count }) => ({ key: status, label: STATUS_LABELS[status], value: count }))}
      format={value => formatCount(value)} />
    <VisualReading
      what={`The ${formatCount(patterns.length)} patterns in the table below, counted by what the lab does with each.`}
      how="Each bar’s length is a number of patterns out of all of them; the number is written beside it."
      why="It shows at a glance how much of common practice you can watch working here, and how much you can only read about."
      notice={`${formatCount(runs)} of ${formatCount(patterns.length)} run here; ${formatCount(needing)} of those need something first, such as a saved model or Ollama, and each card says what.`}
      source="The inventory in web/src/features/map/patterns.ts, written from the code each row names and checked by its test. The Map measures nothing itself."
      limits="A count says nothing about how fully a pattern is shown. The lab’s versions are small and run on this computer; each card says how it differs from larger systems." />
  </figure>;
}

function LatestMeasurement({ source }: { source: EvidenceSource }) {
  const latest = useQuery(latestQuery(source));
  if (latest.isPending) return <Loading label="Reading your latest saved measurement" />;
  if (latest.isError) return <ErrorState error={latest.error} retry={() => void latest.refetch()} />;
  if (latest.data === null) {
    const nothing = NOTHING_SAVED[source];
    return <Empty title="Nothing saved yet" hint={nothing.hint} action={<Link className="button button--small" to={nothing.action.href}>{nothing.action.label}</Link>} />;
  }
  const { title, when, rows, link, bars } = latest.data;
  return <div className="pattern-latest">
    <p className="pattern-latest__title"><strong>{title}</strong>{when ? `, saved ${when}` : ""}</p>
    {bars && <BarList label={bars.label} items={bars.items} format={value => value.toFixed(3)} />}
    {latest.data.note && <p>{latest.data.note}</p>}
    <dl className="pattern-latest__rows">
      {rows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
    <p><Link to={link.href}>{link.label}</Link></p>
    <p className="pattern-latest__source">Read from {latest.data.source}.</p>
  </div>;
}

function PatternCard({ pattern, headingRef }: { pattern: Pattern; headingRef: React.RefObject<HTMLHeadingElement | null> }) {
  return <section className="pattern-card" id="pattern-card" aria-labelledby="pattern-name">
    <h2 id="pattern-name" ref={headingRef} tabIndex={-1}>{pattern.name}</h2>
    <p><StatusMark status={pattern.status} /> <span className="pattern-card__meaning">{STATUS_MEANINGS[pattern.status]}</span></p>
    <p className="pattern-card__plain">{pattern.plain}</p>
    <p>Its name outside the lab: <GlossaryTerm term={pattern.term} /></p>
    <h3>The problem it solves</h3>
    <p><Prose text={pattern.problem} /></p>
    <h3>The steps</h3>
    <ol className="pattern-flow" aria-label={`Steps of ${pattern.name}`}>
      {pattern.flow.map(step => <li key={step}><span className="pattern-flow__step">{step}</span></li>)}
    </ol>
    <h3>What it costs</h3>
    <p><Prose text={pattern.tradeOff} /></p>
    <h3>Watch for</h3>
    <p><Prose text={pattern.watch} /></p>
    {pattern.status === "runs" && <>
      <h3>See it working</h3>
      <ul className="pattern-card__links">
        {pattern.where.map(link => <li key={link.href}><Link to={link.href}>{link.label}</Link></li>)}
      </ul>
      {pattern.needs && <p><strong>Needs: </strong><Prose text={pattern.needs} /></p>}
      <h3>What that screen measures</h3>
      <p><Prose text={pattern.measures!} /></p>
      <h3>Your latest saved measurement</h3>
      {pattern.latest ? <LatestMeasurement key={pattern.latest} source={pattern.latest} /> : <p><Prose text={pattern.noLatest!} /></p>}
    </>}
    <h3>In the lab, and elsewhere</h3>
    <p><Prose text={pattern.scale} /></p>
    {pattern.outside && <p><Prose text={pattern.outside.text} /> Source: <a href={pattern.outside.source.href} rel="noreferrer">{pattern.outside.source.label}</a> (opens a page outside the lab).</p>}
    <p>Read more: <Link to={pattern.manual.href}>{pattern.manual.label}</Link></p>
  </section>;
}

export function PatternsView() {
  const [params, setParams] = useSearchParams();
  const [filter, setFilter] = useState<Filter>("all");
  const headingRef = useRef<HTMLHeadingElement>(null);
  const chosenByPerson = useRef(false);
  const selected = patterns.find(p => p.id === params.get("pattern")) ?? patterns[0]!;
  const shown = filter === "all" ? patterns : patterns.filter(p => p.status === filter);

  useEffect(() => {
    if (!chosenByPerson.current) return;
    chosenByPerson.current = false;
    const heading = headingRef.current;
    heading?.scrollIntoView?.({ block: "start" });
    heading?.focus({ preventScroll: true });
  }, [selected.id]);

  const choose = (id: string) => {
    chosenByPerson.current = true;
    setParams(previous => {
      const next = new URLSearchParams(previous);
      next.set("pattern", id);
      return next;
    }, { replace: true });
    if (id === selected.id) headingRef.current?.focus();
  };

  return <div className="patterns">
    <p className="patterns__intro">
      Most AI systems are built from the same handful of ideas: test on data the model has not seen, look things up
      before answering, keep work you will need again, measure how long a person waits. Each row below is one of
      those ideas, called a pattern, with the name people use for it at work. Each is marked by what this lab does
      with it, and the gaps are shown on purpose.
    </p>
    <Coverage />
    <div className="patterns__layout">
      <div className="patterns__list">
        <div className="patterns__filter" role="group" aria-label="Show patterns">
          {(["all", ...STATUSES] as Filter[]).map(value => {
            const count = value === "all" ? patterns.length : patterns.filter(p => p.status === value).length;
            return <button key={value} type="button" className="button button--small" aria-pressed={filter === value}
              data-no-explain="view" onClick={() => setFilter(value)}>
              {value === "all" ? "All" : STATUS_LABELS[value]} ({formatCount(count)})
            </button>;
          })}
        </div>
        <TableScroll label="Engineering patterns">
          <table className="data-table patterns__table">
            <caption className="visually-hidden">Engineering patterns</caption>
            <thead><tr><th scope="col">Pattern</th><th scope="col">In this lab</th></tr></thead>
            <tbody>
              {shown.map(pattern => <tr key={pattern.id}>
                <th scope="row">
                  <button type="button" className="patterns__row-button" data-no-explain="selection"
                    aria-pressed={pattern.id === selected.id} aria-controls="pattern-card" onClick={() => choose(pattern.id)}>
                    {pattern.name}
                  </button>
                  <span className="patterns__problem">{pattern.plain}</span>
                </th>
                <td><StatusMark status={pattern.status} /></td>
              </tr>)}
            </tbody>
          </table>
        </TableScroll>
        <p className="patterns__note">
          Statuses come from reading the code each card names. The <Link to={guideHref("docs/engineering-patterns.md")}>engineering
          patterns guide</Link> lists every pattern with the same text.
        </p>
      </div>
      <PatternCard pattern={selected} headingRef={headingRef} />
    </div>
  </div>;
}
