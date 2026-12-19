import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { layers, modelsLayer } from "./layers";
import { PatternsView } from "./PatternsView";
import "./map.css";

const VIEWS = [["stack", "Application layers", "/map"], ["patterns", "Engineering patterns", "/map?view=patterns"]] as const;

export function MapScreen() {
  const [params] = useSearchParams();
  const view = params.get("view") === "patterns" ? "patterns" : "stack";
  return (
    <Page title="Map" guide={view === "patterns" ? "patterns" : "map"} lede={view === "patterns"
      ? "The ideas AI systems are commonly built from, and what this lab does with each: runs here, explained only, or not in the lab yet."
      : "A chat app is more than its model: a screen, server code, stored documents and the model each do one job. Use the map to see where a change belongs (a better search, a different model, a new screen) and which screen of this lab runs that part."}>
      <nav className="map-views" aria-label="Map views">
        {VIEWS.map(([id, label, to]) => <Link key={id} className="button" to={to} aria-current={view === id ? "page" : undefined}>{label}</Link>)}
      </nav>
      {view === "patterns" ? <><PatternsView /><ExplainPanel topic="engineering_patterns" /></> : <StackView />}
    </Page>
  );
}

function StackView() {
  const [selected, select] = useState(modelsLayer);
  return (
    <>
      <div className="stack-map">
        <svg className="stack-map__diagram" viewBox="0 0 320 288" role="group" aria-label="Application layers">
          {layers.map((layer, index) => (
            <g key={layer.name} className="stack-map__layer" transform={`translate(0 ${index * 47 + 2})`}
              role="button" data-no-explain="selection" tabIndex={0} aria-label={layer.name} aria-pressed={selected === layer}
              aria-controls="layer-details" onClick={() => select(layer)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  select(layer);
                }
              }}>
              <path className="stack-map__edge" d="M3 10 L17 2 H316 V33 L302 42 H3 Z" />
              <path className="stack-map__face" d="M3 10 H302 V42 H3 Z" />
              <text x="16" y="26" dominantBaseline="middle">{layer.name}</text>
              {selected === layer && <path className="stack-map__mark" d="m277 26 4 4 8-9" />}
            </g>
          ))}
        </svg>
        <section className="stack-map__detail" id="layer-details" aria-labelledby="layer-name">
          <h2 id="layer-name">{selected.name}</h2>
          <h3>What it does</h3>
          <p>{selected.purpose}</p>
          <h3>Open tools</h3>
          <p>{selected.tools}</p>
          <p className="stack-map__note">These tools change quickly. Naming an example implies no endorsement.</p>
          <h3>In this lab</h3>
          <p>{selected.lab}</p>
          <h3>See it working</h3>
          <div role="group" aria-labelledby="stack-here">
            <p id="stack-here" className="stack-map__availability">Here now</p>
            <p>{selected.next}</p>
            <ul className="stack-map__links">
              {selected.links.map(({ href, label, document }) => (
                <li key={href}>{document
                  ? <a href={href}>{label}</a>
                  : <Link to={href}>{label}</Link>}</li>
              ))}
            </ul>
          </div>
        </section>
      </div>
      <ExplainPanel topic="application_stack" />
    </>
  );
}
