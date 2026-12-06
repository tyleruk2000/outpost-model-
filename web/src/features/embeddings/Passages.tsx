import { GlossaryTerm } from "../../components/GlossaryTerm";
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { Explained } from "../../components/ControlHelp";
import { Fragment, useId, useLayoutEffect, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { corpusApi, PRIVATE_REFUSAL, SPLITS, volatileReads, type Counts, type Detail, type PassageDetail, type PassageRow, type Split } from "./api";

export const splitNames = { train: "Train", validation: "Validation", final: "Final" } as const;
export const sourceNames = { authored: "Authored example", local: "Local folder", outpost_docs: "Pinned Outpost documentation" } as const;
const splitPurpose = { train: "Examples for practice", validation: "Check choices during development", final: "Keep for a separate later check" } as const;
const exclusionNames: Record<string, string> = {
  unlisted_markdown_files: "Markdown files outside the selection",
  candidate_files_excluded_by_review: "Candidate files excluded after review",
  headings_in_excluded_candidate_files: "Headings in those excluded files",
  unselected_headings_in_retained_files: "Unselected headings in the chosen files",
  duplicate_passages: "Duplicate passages removed",
  weak_short_bodies: "Passages under 40 bytes left ungraded",
  weak_heading_phrase_bodies: "Passages containing the heading phrase",
  weak_unjudged_fragments: "Fragments left ungraded",
  weak_duplicate_queries: "Repeated heading questions skipped",
  weak_queries_without_support: "Heading questions without a usable answer",
  weak_train_queries_without_negative: "Train questions without a usable unrelated passage",
  weak_negative_edges_without_grade: "Potential unrelated passages left ungraded",
  weak_negative_candidates_omitted: "Potential unrelated passages excluded",
};

export function HeadingLabels() {
  return <p>The lab uses a heading as a question about its section to suggest grades. A person might ask about the same passage in different words.</p>;
}

export function ExclusionRows({ exclusions }: { exclusions: Detail["selection_policy"]["exclusions"] }) {
  return <>{exclusions.map(({ reason, count }) => <li key={reason}>
    {exclusionNames[reason] ?? reason.replaceAll("_", " ")} · {count}
  </li>)}</>;
}

export function SplitChart({ splits }: { splits: Record<Split, Counts> }) {
  const caption = useId();
  const largest = Math.max(1, ...SPLITS.map(split => splits[split].passages));
  return <figure className="corpus-chart" aria-labelledby={caption}>
    <figcaption id={caption}>Passage counts by split</figcaption>
    <ul className="corpus-list" role="list">
      {SPLITS.map(split => {
        const value = splits[split];
        return <li key={split} data-split={split}>
          <div className="corpus-chart__text">
            <strong>{splitNames[split]}</strong>
            <span>{value.passages} {value.passages === 1 ? "passage" : "passages"}</span>
            <span className="corpus-muted">{value.families} {value.families === 1 ? "family" : "families"} · {value.sources} {value.sources === 1 ? "source" : "sources"}</span>
          </div>
          <div className="corpus-chart__track" aria-hidden="true"><span style={{ inlineSize: `${value.passages / largest * 100}%` }} /></div>
          <span className="corpus-muted">{splitPurpose[split]}</span>
        </li>;
      })}
    </ul>
  </figure>;
}

export function SplitSelect({ value, onChange }: { value: "" | Split; onChange: (split: "" | Split) => void }) {
  return <Explained id="embeddings.corpus.split">{control => <label>Split
    <select {...control} value={value} onChange={event => onChange(event.target.value as "" | Split)}>
      <option value="">All splits</option>
      {SPLITS.map(split => <option key={split} value={split}>{splitNames[split]}</option>)}
    </select>
  </label>}</Explained>;
}

export function passageTitle(passage: PassageRow) {
  return passage.heading_path.join(" › ") || passage.source_path.split("/").at(-1) || passage.source_path;
}

export function PassageCard({ passage, select, selected }: {
  passage: PassageRow;
  select: (id: string) => void;
  selected?: boolean;
}) {
  return <article className="corpus-card">
    <div>
      <button type="button" className="corpus-title-button" data-no-explain="selection" onClick={() => select(passage.id)} aria-pressed={selected}>
        {passageTitle(passage)}
      </button>
      <p className="corpus-muted">{splitNames[passage.split]} · {passage.family_id} · <code>{passage.source_path}</code></p>
    </div>
    <p className="corpus-copied">{passage.preview}</p>
  </article>;
}

/** The server supplies original offsets; subtract the excerpt base before slicing its UTF-8. */
function SourceExcerpt({ passage }: { passage: PassageDetail }) {
  const { excerpt, ranges } = passage;
  const bytes = new TextEncoder().encode(excerpt.text);
  const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
  const slice = (from: number, to: number) => decoder.decode(bytes.subarray(from - excerpt.byte_start, to - excerpt.byte_start));
  return <pre className="corpus-original" aria-label="Original excerpt with retained byte ranges">
    {ranges.map(([start, end], index) => <Fragment key={start}>
      {slice(ranges[index - 1]?.[1] ?? excerpt.byte_start, start)}
      <mark>{slice(start, end)}</mark>
    </Fragment>)}
    {slice(ranges.at(-1)?.[1] ?? excerpt.byte_start, excerpt.byte_end)}
  </pre>;
}

export function PassageInspector({ passage, focus = false }: { passage: PassageDetail; focus?: boolean }) {
  const label = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => {
    if (focus) heading.current?.focus();
  }, [passage.id, focus]);
  return <section className="corpus-inspector" aria-labelledby={label}>
    <h3 id={label} ref={heading} tabIndex={-1}>Passage inspector</h3>
    <ol className="corpus-strip" aria-label="From source to stored passage">
      <li>Source</li><li>Retained excerpt</li><li>Stored passage</li>
    </ol>
    <div>
      <strong>{passageTitle(passage)}</strong>
      <p className="corpus-muted"><code>{passage.source_path}</code> · {splitNames[passage.split]} · {passage.family_id}</p>
    </div>
    <figure className="corpus-excerpt">
      <figcaption>Original excerpt <span className="corpus-muted">· highlighted text was kept</span></figcaption>
      <SourceExcerpt passage={passage} />
      <p className="corpus-muted">Retained UTF-8 byte ranges {passage.ranges.map(([start, end]) => `[${start}, ${end})`).join(", ")}</p>
    </figure>
    <figure className="corpus-excerpt">
      <figcaption>Stored passage</figcaption>
      <pre className="corpus-stored">{passage.text}</pre>
    </figure>
    <details>
      <summary>Byte ranges and source details</summary>
      <p className="corpus-muted">Each range includes its starting byte and stops before its ending byte. A character may take several bytes.</p>
      <dl className="corpus-data">
        <dt>Passage ID</dt><dd><code>{passage.id}</code></dd>
        <dt>Original excerpt range</dt><dd><code>[{passage.excerpt.byte_start}, {passage.excerpt.byte_end})</code></dd>
        <dt>Extraction version</dt><dd>{passage.extraction_version}</dd>
        <dt>Source revision</dt><dd><code>{passage.source_revision ?? "No revision recorded"}</code></dd>
        <dt>Source licence</dt><dd>{passage.source_licence ?? "No licence recorded"}</dd>
        <dt>Passage SHA-256</dt><dd><code>{passage.text_sha256}</code></dd>
        <dt>Source SHA-256</dt><dd><code>{passage.source_byte_sha256}</code></dd>
      </dl>
    </details>
  </section>;
}

/**
 * One saved passage in full. A private corpus's text is sent only with the person's
 * agreement (the server refuses it otherwise), so a refusal for that reason asks here
 * and the agreement lasts while this view is open, as the grading view's does.
 */
export function SavedPassage({ bundleId, selected }: { bundleId: string; selected: string }) {
  const [confirmed, setConfirmed] = useState(false);
  const box = useRef<HTMLInputElement>(null);
  // The corpus's own record says whether it is private (the corpus page has usually read it
  // already), so a private passage is not asked for before the agreement only to be refused.
  const corpus = useQuery({
    ...volatileReads, queryKey: ["embedding-bundle", bundleId],
    queryFn: ({ signal }) => corpusApi.detail(bundleId, signal),
  });
  const knownPrivate = corpus.data?.private === true && !confirmed;
  const query = useQuery({
    queryKey: ["embedding-passage", bundleId, selected, confirmed], ...volatileReads,
    queryFn: ({ signal }) => corpusApi.passage(bundleId, selected, confirmed, signal),
    enabled: !corpus.isPending && !knownPrivate,
  });
  const asking = knownPrivate || (query.isError && query.error instanceof ApiError && query.error.code === PRIVATE_REFUSAL);
  // The person asked for this passage: the question takes the focus before paint.
  useLayoutEffect(() => { if (asking) box.current?.focus(); }, [asking]);
  if (asking) return <div className="corpus-inspector">
    <p>This corpus is private: it was made from your own files. Its passages are shown in full only after you agree.</p>
    <Explained id="embeddings.passage.private_ack">{control => <label className="corpus-check">
      <input {...control} ref={box} type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)} />
      Show this private corpus's passages in full on this screen.
    </label>}</Explained>
  </div>;
  if (query.isPending) return <Loading label="Opening the passage" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  return <PassageInspector passage={query.data} focus />;
}

export function Sources({ bundle, initialPassage = "" }: { bundle: Detail; initialPassage?: string }) {
  const [split, setSplit] = useState<"" | Split>("");
  const [family, setFamily] = useState("");
  const [source, setSource] = useState("");
  const [selected, setSelected] = useState(initialPassage);
  const families = bundle.families.filter(item => !split || item.split === split);
  const sources = bundle.sources.filter(item => (!split || item.split === split) && (!family || item.family_id === family));

  return <section className="corpus-panel" aria-labelledby="corpus-sources">
    <h2 id="corpus-sources">Sources and passages</h2>
    <p><b>Why split the sources?</b> A <GlossaryTerm term="source family">family</GlossaryTerm> groups related documents and questions, such as a manual and its checklist.
      Each family goes whole into one <GlossaryTerm term="split" />, a share of the corpus with one job: Train examples change the weights,{" "}
      <GlossaryTerm term="validation split">Validation</GlossaryTerm> checks choices during development, and <GlossaryTerm term="final split">Final</GlossaryTerm> is
      kept for a separate later check. Keeping families whole means held-back examples are not near copies of practice ones.</p>
    <SplitChart splits={bundle.splits} />
    <div className="corpus-fields">
      <SplitSelect value={split} onChange={value => { setSplit(value); setFamily(""); setSource(""); setSelected(""); }} />
      <Explained id="embeddings.corpus.family">{control => <label>Source family
        <select {...control} value={family} onChange={event => { setFamily(event.target.value); setSource(""); setSelected(""); }}>
          <option value="">All families</option>
          {families.map(item => <option key={item.id} value={item.id}>{item.id} · {splitNames[item.split]}</option>)}
        </select>
      </label>}</Explained>
      <Explained id="embeddings.corpus.source_file">{control => <label>Source file
        <select {...control} value={source} onChange={event => { setSource(event.target.value); setSelected(""); }}>
          <option value="">All source files</option>
          {sources.map(item => <option key={item.id} value={item.id}>{item.path}</option>)}
        </select>
      </label>}</Explained>
    </div>
    <div className={selected ? "corpus-pair" : undefined}>
      <PassageList bundleId={bundle.bundle_id} split={split} source={source} family={family}
        selected={selected} onSelect={setSelected} />
      {selected && <SavedPassage bundleId={bundle.bundle_id} selected={selected} />}
    </div>
    <details>
      <summary>Overlap checks and source assignments</summary>
      <p>{bundle.overlap_check}</p>
      {!!bundle.near_matches.length && <ul>
        {bundle.near_matches.map(item => <li key={`${item.family_a}-${item.family_b}`}>{item.family_a} and {item.family_b} · {item.reason}</li>)}
      </ul>}
      <ul className="corpus-list corpus-source-assignments" aria-label="Source assignments">
        {bundle.sources.map(item => <li key={item.id}>
          <code>{item.path}</code><span>{item.family_id} · {splitNames[item.split]} · {item.passages} {item.passages === 1 ? "passage" : "passages"}</span>
        </li>)}
      </ul>
    </details>
  </section>;
}

function PassageList({ bundleId, split, source, family, selected, onSelect }: {
  bundleId: string;
  split: "" | Split;
  source: string;
  family: string;
  selected: string;
  onSelect: (id: string) => void;
}) {
  const query = useInfiniteQuery({
    ...volatileReads, queryKey: ["embedding-passages", bundleId, split, source],
    queryFn: ({ signal, pageParam }) => corpusApi.passages(bundleId, split, source, pageParam, signal),
    initialPageParam: null as string | null, getNextPageParam: last => last.next_after,
  });
  if (query.isPending) return <Loading label="Loading passages" />;
  if (query.isError && !query.data) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  const rows = query.data?.pages.flatMap(page => page.items.filter(item => !family || item.family_id === family)) ?? [];
  return <div className="corpus-stack">
    {!!rows.length && <ul className="corpus-list corpus-cards" aria-label="Saved passages">
      {rows.map(passage => <li key={passage.id}><PassageCard passage={passage} select={onSelect} selected={selected === passage.id} /></li>)}
    </ul>}
    {!rows.length && <Empty title={query.hasNextPage ? "No matches on the loaded pages" : "No passages match these filters"}
      hint={query.hasNextPage ? "Load the next page or choose a source file within this family." : "Try another split or source file."} />}
    {query.isFetchNextPageError && <ErrorState error={query.error} />}
    {query.hasNextPage && <button type="button" className="button" data-no-explain="paging" disabled={query.isFetchingNextPage} onClick={() => void query.fetchNextPage()}>
      {query.isFetchingNextPage ? "Loading passages…" : query.isFetchNextPageError ? "Retry loading passages" : "Load more passages"}
    </button>}
  </div>;
}
