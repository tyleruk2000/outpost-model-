import { useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { Page } from "../../components/Page";
import { Empty } from "../../components/StateViews";
import { catalogue } from "./catalogue";
import { guideHref } from "../../content/guideSlugs";
import "./guides.css";

export function Guides() {
  const [query, setQuery] = useState("");
  const words = query.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const results = catalogue.map(({ title, entries }) => ({
    title,
    entries: entries.filter(entry => words.every(word => entry.searchText.includes(word))),
  })).filter(group => group.entries.length > 0);
  const count = results.reduce((sum, group) => sum + group.entries.length, 0);

  return <Page title="Guides" lede="Read the walkthrough, explanations, experiments and reference guides without leaving the lab.">
    <p className="guides-start">New to AI? Start with the <Link to="/learn">Learning path</Link>, then read the <Link to={guideHref("docs/concepts/README.md")}>Concept guides</Link>: they list the ideas in the order each builds on the last.</p>
    <div className="guides-search">
      <Explained id="guides.contents.search">
        {control => <label className="field">
          <span className="field__label">Search guides</span>
          <input {...control} className="field__input" type="search" value={query} onChange={event => setQuery(event.target.value)} />
        </label>}
      </Explained>
    </div>
    {words.length > 0 && <p role="status">{count} {count === 1 ? "guide" : "guides"} found</p>}
    {results.length === 0 ? <Empty title="No guides found" hint="Try another word or clear the search." /> :
      <nav className="guides-contents" aria-label="Guide contents">
        {results.map(group => <section className="guides-contents__group" key={group.title}>
          <h2>{group.title}</h2>
          <ul>{group.entries.map(entry => <li key={entry.slug}>
            <Link to={guideHref(entry.sourcePath)}>{entry.title}</Link>
          </li>)}</ul>
        </section>)}
      </nav>}
  </Page>;
}
