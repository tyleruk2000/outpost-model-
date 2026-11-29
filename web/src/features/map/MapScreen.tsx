import { useState } from "react";
import { Link } from "react-router";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { layers, modelsLayer } from "./layers";
import "./map.css";

export function MapScreen() {
  const [selected, select] = useState(modelsLayer);
  return (
    <Page title="Map" lede="Today the lab shows the bottom of the application stack in depth and the upper layers hardly at all. Select a layer to see what it does.">
      <div className="stack-map">
        <svg className="stack-map__diagram" viewBox="0 0 320 288" role="group" aria-label="Application layers">
          {layers.map((layer, index) => (
            <g key={layer.name} className="stack-map__layer" transform={`translate(0 ${index * 47 + 2})`}
              role="button" tabIndex={0} aria-label={layer.name} aria-pressed={selected === layer}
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
          {selected.planned && <>
            <h3>{selected.planned.title}</h3>
            <p>{selected.planned.description}</p>
          </>}
        </section>
      </div>
      <ExplainPanel topic="application_stack" />
    </Page>
  );
}
