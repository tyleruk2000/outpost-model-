import { useEffect, useMemo, useState } from "react";
import { Link, useLocation, useParams } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { SourceListing, sourceLineCount } from "../../components/SourceCode";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { catalogue, findGuide } from "./catalogue";
import { GuideDocument, useReaderFocus } from "./GuideDocument";
import { findSource } from "./guideAssets";
import { guideHeadings } from "./guideHeadings";
import { guideHref } from "./guideSlugs";
import { decode } from "./links";
import "./guides.css";

const BackToGuides = () => <Link to="/guides">Guide contents</Link>;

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

export function GuideReader() {
  const { slug = "" } = useParams();
  const entry = findGuide(slug);
  if (!entry) return <Page title="Guides">
    <Empty title="Guide unavailable" hint="This guide is missing from this version of the lab." action={<BackToGuides />} />
  </Page>;
  return <GuideDocument entry={entry} />;
}

type SourceResult = { path: string; text: string } | { path: string; error: unknown };

function SourceCode({ path, text }: { path: string; text: string }) {
  const { hash } = useLocation();
  const anchor = decode(hash.slice(1));
  const range = /^L([1-9]\d*)(?:-L([1-9]\d*))?$/.exec(anchor ?? "");
  const headingLine = useMemo(() => path.endsWith(".md")
    ? guideHeadings(text).find(heading => heading.id === anchor)?.line : undefined, [anchor, path, text]);
  const first = range ? Number(range[1]) : headingLine;
  const last = range?.[2] ? Number(range[2]) : first;
  const count = sourceLineCount(text);
  const selection = first !== undefined && last !== undefined && first <= last && last <= count;
  const reader = useReaderFocus(selection ? `L${first}` : undefined, path);
  const name = path.split("/").at(-1) ?? path;
  return <div ref={reader} className="page guide-source">
    <header className="page__header">
      <div>
        <BackToGuides />
        <h1 className="page__title" tabIndex={-1}>{name}</h1>
        <p className="page__lede"><code>{path}</code></p>
      </div>
    </header>
    {hash && !selection && <p role="status">That source line or section is unavailable in this version.</p>}
    <details className="source-disclosure" key={hash} open>
      <summary>Read {name} · {count} {count === 1 ? "line" : "lines"}</summary>
      <p className="code-excerpt__header">Read this file from the Model lab checkout. Use the guide for instructions to run an example.</p>
      <SourceListing source={text} language={name.split(".").at(-1) ?? ""}
        selected={selection ? first : undefined} selectedEnd={selection ? last : undefined}
        guideFile label={`Source of ${name}`} />
    </details>
  </div>;
}

export function GuideSource() {
  const { "*": path = "" } = useParams();
  const load = findSource(path);
  const [result, setResult] = useState<SourceResult>();
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!load) return;
    let active = true;
    void load().then(
      text => { if (active) setResult({ path, text }); },
      error => { if (active) setResult({ path, error }); },
    );
    return () => { active = false; };
  }, [load, path, attempt]);
  const current = result?.path === path ? result : undefined;
  useEffect(() => {
    document.title = current && "text" in current ? `${path.split("/").at(-1)} · Model lab` : "Guide source · Model lab";
  }, [current, path]);
  if (current && "text" in current) return <SourceCode path={path} text={current.text} />;
  return <Page title="Guide source">
    {!load ? <Empty title="Source unavailable" hint="This file is missing from this version of the lab." action={<BackToGuides />} /> :
      current ? <><ErrorState error={new Error("The lab could not load this source file.")} retry={() => {
        setResult(undefined);
        setAttempt(previous => previous + 1);
      }} /><BackToGuides /></> : <Loading label="Loading the source" />}
  </Page>;
}
