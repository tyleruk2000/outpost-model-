/**
 * Section 5: the baselines, with no training (`GET /api/narrow/baselines`, read only after a
 * press): the rule and the counted model on the development cases, with intervals, by kind of
 * slip, and case by case. The authored test is not read.
 */
import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { IntervalChart, type IntervalRow, rateRow } from "../../components/IntervalChart";
import { PassRate } from "../../components/PassRate";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { baselinesQuery, type Baselines, type Kind, type Overview } from "./narrowApi";
import { armName, sent } from "./narrowWords";

export function BaselinesSection({ overview }: { overview: Overview }) {
  const [asked, setAsked] = useState(false);
  const baselines = useQuery({ ...baselinesQuery, enabled: asked });
  const result = useRef<HTMLDivElement>(null);
  const shown = !!baselines.data;
  useEffect(() => {
    // After the press, once the result is drawn, move focus to it.
    if (shown && asked) result.current?.focus();
  }, [shown, asked]);
  return <div className="nm-stack">
    <p>Measure the cheapest thing first. The rule needs no training; the <GlossaryTerm term="Counted corrector">counted corrector</GlossaryTerm> only counts, from the new-words lines, how often each letter is dropped, doubled, swapped or replaced. Both are scored on the {formatCount(overview.dev_cases)} development cases, slips code made from the development words. That is the bar the GPT has to clear.</p>
    <div className="nm-actions">
      <Explained action="narrow.baselines.score">
        {control => <button type="button" className="button button--primary" {...control} disabled={baselines.isFetching}
          onClick={() => { setAsked(true); if (asked) void baselines.refetch(); }}>{baselines.isFetching ? "Scoring…" : "Score the baselines"}</button>}
      </Explained>
    </div>
    {!asked ? <p className="nm-caption">Nothing is scored until you press it.</p>
      : baselines.isPending ? <Loading label="Scoring the baselines" />
        : baselines.isError ? <ErrorState error={baselines.error} retry={() => void baselines.refetch()} />
          : <div className="nm-stack" ref={result} tabIndex={-1} aria-label="The baselines’ result"><BaselineResult baselines={baselines.data} /></div>}
  </div>;
}

const KIND_ORDER: Kind[] = ["drop", "double", "swap", "near_key", "first_key", "any_letter", "two"];
const KIND_NAMES: Record<Kind, string> = { drop: "One letter dropped", double: "One letter doubled", swap: "Two side by side swapped",
  near_key: "A key beside it", first_key: "Wrong first key", any_letter: "Any letter replaced", two: "Two slips" };

export function BaselineResult({ baselines }: { baselines: Baselines }) {
  const arms = Object.keys(baselines.arms);
  const rows = arms.map(arm => {
    const rate = baselines.arms[arm]!;
    return rateRow({ id: arm, label: armName(arm), right: rate.k, total: rate.n, unit: "cases", of: "development case", interval: sent(rate) });
  }).filter((row): row is IntervalRow => row !== null);
  return <>
    <ul>{arms.map(arm => { const rate = baselines.arms[arm]!; return <li key={arm}>{armName(arm)}: right on <PassRate right={rate.k} total={rate.n} unit="cases" of="development case" interval={sent(rate)} />.</li>; })}</ul>
    <IntervalChart rows={rows} domain="rate" caption="Right on the development cases, with no training" valueLabel="Share right"
      source="GET /api/narrow/baselines: server/modellab/narrow/jobs.py NarrowLab.baselines" />
    <TableScroll label="Right by kind of slip, development cases">
      <table className="data-table teaching-table">
        <caption>Right by kind of slip, development cases</caption>
        <thead><tr><th scope="col">Kind</th>{arms.map(arm => <th key={arm} scope="col">{armName(arm)}</th>)}</tr></thead>
        <tbody>{KIND_ORDER.map(kind => <tr key={kind}><th scope="row">{KIND_NAMES[kind]}</th>
          {arms.map(arm => { const found = baselines.by_kind[arm]?.[kind]; return <td key={arm} className="nm-num">{found ? `${found.k} of ${found.n}` : "none"}</td>; })}</tr>)}</tbody>
      </table>
    </TableScroll>
    <details className="nm-details">
      <summary>Every development case, with each offer</summary>
      <TableScroll label="Every development case and each baseline's offer">
        <table className="data-table teaching-table">
          <caption>Every development case and each baseline’s offer (“nothing” when it offered none)</caption>
          <thead><tr><th scope="col">Slip</th><th scope="col">Meant</th>{arms.map(arm => <th key={arm} scope="col">{armName(arm)}</th>)}</tr></thead>
          <tbody>{baselines.cases.map(entry => <tr key={entry.id}><td>{entry.slip}</td><td>{entry.word}</td>
            {arms.map(arm => { const offer = entry.offers[arm]; return <td key={arm}>{offer == null ? "nothing" : offer}{offer === entry.word ? " (right)" : ""}</td>; })}</tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </>;
}
