/**
 * Section 1 of Speed, size and quality: where a model can run, before any control. An
 * illustration with a text alternative and a table twin, and a table of what each place
 * buys and costs. Nothing here is measured; every row says so.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Link } from "react-router";
import { guideHref } from "../../content/guideSlugs";
import { TableScroll } from "../../components/TableScroll";

const PLACES = [
  { name: "On the device", line: "No network", work: "The device's own processor" },
  { name: "A nearby data centre", line: "A short network trip", work: "A machine in a nearby city" },
  { name: "One central region", line: "A longer network trip", work: "A machine in one large data centre" },
] as const;

const BUYS: readonly (readonly [string, string, string, string])[] = [
  ["Network round trip", "None", "Short (not measured here)", "Longer (not measured here)"],
  ["Who pays for the machine", "The person", "The provider, in each location", "The provider, in one place"],
  ["How big the model can be", "What the device holds", "What that location's machines hold", "The largest of the three"],
  ["How often a copy sits idle", "Only when the person stops", "Often, if few people are near it", "Least often"],
  ["Measured on this page", "This computer stands in for it", "Only the machine's own work", "Only the machine's own work"],
];

export function WherePanel() {
  return <section className="edge-section" aria-labelledby="edge-where-heading">
    <h2 id="edge-where-heading">Where a model can run</h2>
    <p>A team adding a small model to a notes app, say one that suggests how a sentence goes on, must decide where it runs: on the person’s own device, on a server in a city near them, or in one large data centre far away. Each place changes how long the person waits before the first word, what the first request after a quiet spell costs, and how much of the model fits. Running it close to the person is <GlossaryTerm term="Edge inference">edge inference</GlossaryTerm>.</p>
    <p>This page measures the machine’s own work on this computer, on a GPT you trained: its <GlossaryTerm term="Time to first token">time to first token</GlossaryTerm>, its later tokens a second, a <GlossaryTerm term="Cold start">cold start</GlossaryTerm> in three rungs, its memory, and what storing it in fewer bits changes. It cannot measure the network between the person and the machine; under a saved bench, “Near or far” says which parts of the wait it leaves out. The guide <Link to={guideHref("docs/real-world/edge-inference.md")}>Running a model close to the person</Link> follows the same questions, with what some platforms say about themselves, quoted from their own pages with the date they were read.</p>
    <figure className="edge-places">
      <svg viewBox="0 0 720 230" role="img" aria-labelledby="edge-places-title edge-places-description">
        <title id="edge-places-title">Illustration: three places a model can run</title>
        <desc id="edge-places-description">A person on the left. A dashed line, not measured here, runs to two of three places: on the device (no line), a nearby data centre and one central region (the farthest). In each place the machine's own work is drawn in green, the part this page measures on this computer.</desc>
        <rect className="edge-places__box" x="10" y="80" width="90" height="60" rx="8" />
        <text x="55" y="115" textAnchor="middle">The person</text>
        {PLACES.map((place, index) => {
          const x = 180 + index * 180;
          return <g key={place.name}>
            {index > 0 && <path className="edge-places__line" d={`M100 100 H 125 V ${6 + index * 12} H ${x + 80} V 40`} />}
            <rect className="edge-places__box" x={x} y="40" width="160" height="150" rx="8" />
            <text x={x + 80} y="66" textAnchor="middle">{place.name}</text>
            <text className="edge-places__note" x={x + 80} y="84" textAnchor="middle">{place.line}</text>
            {index > 0 && <text className="edge-places__note" x={x + 80} y="99" textAnchor="middle">not measured</text>}
            <rect className="edge-places__measured" x={x + 6} y="105" width="148" height="60" rx="6" />
            <text x={x + 80} y="132" textAnchor="middle">The machine’s work</text>
            <text className="edge-places__note" x={x + 80} y="152" textAnchor="middle">measured on this computer</text>
          </g>;
        })}
      </svg>
      <figcaption className="edge-caption">Illustration, not to scale. Only the inner boxes, “the machine’s work”, are measured on this page, and only on this computer.</figcaption>
    </figure>
    <TableScroll label="The three places, as a table">
      <table className="data-table teaching-table">
        <caption>The three places, as a table (illustration)</caption>
        <thead><tr><th scope="col">Place</th><th scope="col">Between the person and the machine</th><th scope="col">The machine’s own work</th><th scope="col">On this page</th></tr></thead>
        <tbody>{PLACES.map(place => <tr key={place.name}><th scope="row">{place.name}</th><td>{place.line}</td><td>{place.work}</td><td>Measured on this computer, which stands in for it</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <TableScroll label="What each place buys and costs">
      <table className="data-table teaching-table">
        <caption>What each place buys and costs (reasoning, not measured)</caption>
        <thead><tr><th scope="col">Reasoning, not measured</th><th scope="col">On the device</th><th scope="col">A nearby data centre</th><th scope="col">One central region</th></tr></thead>
        <tbody>{BUYS.map(([row, ...cells]) => <tr key={row}><th scope="row">{row}</th>{cells.map((cell, index) => <td key={index}>{cell}</td>)}</tr>)}</tbody>
      </table>
    </TableScroll>
  </section>;
}
