import { useEffect, useMemo, useState } from "react";
import { Link, useLocation, useParams } from "react-router";
import { SourceListing, sourceLineCount } from "../../components/SourceCode";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { findGuide } from "./catalogue";
import { GuideDocument, useReaderFocus } from "./GuideDocument";
import { findSource } from "./guideAssets";
import { guideHeadings } from "../../content/guideHeadings";
import { decode } from "./links";
import "./guides.css";

// The reader and the source view, apart from the contents in Guides.tsx, so opening the
// contents does not also load the Markdown renderer, its diagrams and the glossary links.
const BackToGuides = () => <Link to="/guides">Guide contents</Link>;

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
