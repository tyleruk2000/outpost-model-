import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import { Link } from "react-router";
import { formatBytes } from "../../components/format";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { variables } from "./Answers";
import { catalogueKey, catalogueQuery, evidenceQuery, knowledge, knowledgePath } from "./api";
import { SearchComparison } from "./SearchComparison";
import { armTitle, modelTitle, retrievalTitle, short, stateTitle, Table, Text } from "./Teaching";
import type { Collection, Comparison, DeletePreview, Level, Summary } from "./types";

const labels: Record<Collection, string> = {
  snapshots: "Document snapshots", searches: "Search receipts", comparisons: "Answer attempts",
};
const singular: Record<Collection, string> = { snapshots: "Snapshot", searches: "Search", comparisons: "Answer attempt" };

export function EvidenceActions({ collection, id, privateCopy, onDeleted }: {
  collection: Collection; id: string; privateCopy: boolean; onDeleted?: (() => void) | undefined;
}) {
  const client = useQueryClient();
  const description = useId();
  const [asking, setAsking] = useState<"export" | "delete" | null>(null);
  const preview = useMutation({ mutationFn: () => knowledge.deletePreview(collection, id) });
  const exportCopy = useMutation({ mutationFn: () => knowledge.exportCopy(collection, id, privateCopy),
    onSuccess: blob => {
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `knowledge-${collection}-${id}.json`;
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(url), 0);
      setAsking(null);
    },
  });
  const remove = useMutation({
    mutationFn: (plan: DeletePreview) => knowledge.deleteCopy(collection, id, plan.dependants.map(item => item.id)),
    onSuccess: (_body, plan) => {
      setAsking(null);
      for (const target of [{ collection, id }, ...plan.dependants]) {
        client.removeQueries({ queryKey: evidenceQuery(target.collection, target.id).queryKey });
      }
      void client.invalidateQueries({ queryKey: catalogueKey });
      void client.invalidateQueries({ queryKey: ["storage"] });
      onDeleted?.();
    },
  });
  const busy = exportCopy.isPending || remove.isPending;
  const cancel = () => { setAsking(null); remove.reset(); exportCopy.reset(); };
  const inspect = () => { remove.reset(); preview.mutate(); setAsking("delete"); };

  return <div className="kb-stack">
    <div className="kb-actions">
      <Explained action="knowledge.evidence.export">
        {control => <button {...control} type="button" className="button button--small" disabled={busy} aria-expanded={asking === "export"}
          onClick={() => privateCopy ? setAsking("export") : exportCopy.mutate()}>Export JSON</button>}
      </Explained>
      <button type="button" className="button button--small" disabled={busy} aria-expanded={asking === "delete"} data-no-explain="disclosure" onClick={inspect}>Review deletion</button>
    </div>
    {asking === "export" && <div className="kb-budget" role="group" aria-labelledby={description}><p id={description}>Export a private copy?</p>
      <p className="section__note">This JSON may include private text, questions or answers. Anyone with the downloaded file can read it.</p>
      <div className="kb-actions"><Explained action="knowledge.evidence.export_private">
        {control => <button {...control} type="button" className="button" disabled={busy} onClick={() => exportCopy.mutate()}>Export private JSON</button>}
      </Explained>
        <Explained action="knowledge.evidence.cancel_export">
          {control => <button {...control} type="button" className="button" disabled={busy} onClick={cancel}>Cancel</button>}
        </Explained></div>
    </div>}
    {asking === "delete" && <div className="kb-budget" role="group" aria-labelledby={description}>
      <p id={description}><strong>Review permanent deletion of {singular[collection].toLowerCase()} {short(id)}</strong></p>
      <p className="section__note">This removes the evidence copy from the lab. Original datasets and model checkpoints stay available in their own screens.</p>
      {preview.isPending && <Loading label="Checking dependent evidence" />}
      {preview.isError && <ErrorState error={preview.error} retry={inspect} />}
      {preview.data && (preview.data.dependants.length ?
        <><p>The following dependent copies will also be removed:</p><ul>{preview.data.dependants.map(item =>
          <li key={item.id}>{singular[item.collection]} <code>{item.id}</code></li>)}</ul></> :
        <p>There are no dependent copies.</p>)}
      <div className="kb-actions">
        <Explained action="knowledge.evidence.delete">
          {control => <button {...control} type="button" className="button" disabled={!preview.data || busy}
            onClick={() => { if (preview.data) remove.mutate(preview.data); }}>Permanently delete listed copies</button>}
        </Explained>
        <Explained action="knowledge.evidence.cancel_delete">
          {control => <button {...control} type="button" className="button" disabled={busy} onClick={cancel}>Cancel</button>}
        </Explained>
      </div>
    </div>}
    {exportCopy.isError && <ErrorState error={exportCopy.error} />}
    {remove.isError && <ErrorState error={remove.error} />}
  </div>;
}

function Row({ item, collection, onCompare, pinned, helpId }: {
  item: Summary; collection: Collection; onCompare: (id: string) => void; pinned: string[]; helpId: string;
}) {
  const itemName = useId();
  const unavailable = item.unavailable === true;
  const maximum = collection === "searches" ? 3 : 2;
  return <li className="kb-history-row">
    <div>
      <Link id={itemName} to={knowledgePath(collection, item.id)}>{singular[collection]} <code>{short(item.id)}</code></Link>
      {unavailable ? <p className="section__note">Saved file unavailable or damaged.</p> : <p className="section__note">
        {collection === "snapshots" && `Dataset ${short(item.dataset_id ?? "")} · ${item.record_count} records · ${item.chunk_count} chunks · `}
        {collection === "searches" && `${item.retrieval_kind ? retrievalTitle[item.retrieval_kind] : "Unknown search method"} · ${item.selected_count} selected of ${item.candidate_count} candidates · `}
        {collection === "comparisons" && `${item.state ? stateTitle[item.state] : "Unknown state"} · ${item.model_kind === "native" ? "Lab GPT" : "Ollama"} · ${item.created_at ? new Date(item.created_at).toLocaleString("en-GB") : "Date unavailable"} · `}
        {formatBytes(item.bytes)}{item.private && " · Private"}
      </p>}
    </div>
    {!unavailable && collection === "searches" && <label className="kb-check">
      <input type="checkbox" aria-labelledby={`${itemName}-compare ${itemName}`} data-explain="knowledge.evidence.compare_search"
        aria-describedby={helpId} checked={pinned.includes(item.id)}
        disabled={!pinned.includes(item.id) && pinned.length >= maximum} onChange={() => onCompare(item.id)} />
 Compare<span hidden id={`${itemName}-compare`}>Compare this search</span>
    </label>}
    {!unavailable && collection === "comparisons" && <label className="kb-check">
      <input type="checkbox" aria-labelledby={`${itemName}-compare ${itemName}`} data-explain="knowledge.evidence.compare_attempt"
        aria-describedby={helpId} checked={pinned.includes(item.id)}
        disabled={!pinned.includes(item.id) && pinned.length >= maximum} onChange={() => onCompare(item.id)} />
 Compare<span hidden id={`${itemName}-compare`}>Compare this attempt</span>
    </label>}
  </li>;
}

function CollectionPage({ collection, onCompare, pinned }: {
  collection: Collection; onCompare: (id: string) => void; pinned: string[];
}) {
  const [cursors, setCursors] = useState<string[]>([]);
  const searchHelp = useExplained("knowledge.evidence.compare_search");
  const attemptHelp = useExplained("knowledge.evidence.compare_attempt");
  const help = collection === "searches" ? searchHelp.help : attemptHelp.help;
  const after = cursors.at(-1);
  const query = useQuery(catalogueQuery(after ? { collection, id: after } : undefined));
  const result = query.data?.[collection];
  return <div className="kb-stack">
    <h3>{labels[collection]}</h3>
    {query.isPending && <Loading label={`Loading ${labels[collection].toLowerCase()}`} />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {result && (result.items.length === 0 ? <p className="section__note">No saved {labels[collection].toLowerCase()} on this page.</p> : <>
      {collection !== "snapshots" && result.items.some(item => item.unavailable !== true) && <ControlHelp {...help} />}
      <ul className="kb-history-list">{result.items.map(item => <Row key={item.id} item={item}
        collection={collection} onCompare={onCompare} pinned={pinned} helpId={help.describedId} />)}</ul></>)}
    {(cursors.length > 0 || result?.next) && <div className="kb-actions">
      <button type="button" className="button button--small" data-no-explain="paging" aria-label={`Previous ${labels[collection].toLowerCase()}`} disabled={!cursors.length}
        onClick={() => setCursors(cursors.slice(0, -1))}>Previous</button>
      <span>Page {cursors.length + 1}</span>
      <button type="button" className="button button--small" data-no-explain="paging" aria-label={`Next ${labels[collection].toLowerCase()}`} disabled={!result?.next}
        onClick={() => { if (result?.next) setCursors([...cursors, result.next]); }}>Next</button>
    </div>}
  </div>;
}

export function History({ initialComparison, focusOnOpen, level }: { initialComparison?: string | undefined; focusOnOpen: boolean; level: Level }) {
  const details = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    if (focusOnOpen && details.current) {
      details.current.open = true;
      details.current.querySelector("summary")?.focus();
    }
  }, [focusOnOpen]);
  const [ids, setIds] = useState<string[]>(initialComparison ? [initialComparison] : []);
  const [opened, setOpened] = useState(false);
  const [searchIds, setSearchIds] = useState<string[]>([]);
  const [searchesOpened, setSearchesOpened] = useState(false);
  const toggleSearch = (id: string) => {
    setSearchesOpened(false);
    setSearchIds(old => old.includes(id) ? old.filter(item => item !== id) : old.length < 3 ? [...old, id] : old);
  };
  const toggle = (id: string) => {
    setOpened(false);
    setIds(old => old.includes(id) ? old.filter(item => item !== id) : old.length < 2 ? [...old, id] : old);
  };
  return <details ref={details} className="kb-panel kb-details" id="saved-evidence">
    <summary>Saved evidence and model comparisons</summary>
    <p className="section__note">Select three search receipts to compare retrieval. Select two answer attempts to check another model or a changed note. These copies reopen without running search or a model.</p>
    <div className="kb-history-grid">
      {(["snapshots", "searches", "comparisons"] as const).map(collection =>
        <CollectionPage key={collection} collection={collection} pinned={collection === "searches" ? searchIds : ids}
          onCompare={collection === "searches" ? toggleSearch : toggle} />)}
    </div>
    <div className="kb-actions">
      <button type="button" className="button" data-no-explain="view" disabled={searchIds.length !== 3} onClick={() => setSearchesOpened(true)}>Compare three saved searches</button>
      {searchIds.length > 0 && <Explained action="knowledge.evidence.clear_searches">
        {control => <button {...control} type="button" className="button button--small" onClick={() => {
          setSearchIds([]); setSearchesOpened(false);
        }}>Clear search selection</button>}
      </Explained>}
      <span>{searchIds.length} of 3 searches selected</span>
    </div>
    {searchesOpened && <SearchComparison ids={searchIds} level={level} />}
    <div className="kb-actions"><button type="button" className="button" data-no-explain="view" disabled={ids.length !== 2}
      onClick={() => setOpened(true)}>Compare two saved attempts</button>
      {ids.length > 0 && <Explained action="knowledge.evidence.clear_attempts">
        {control => <button {...control} type="button" className="button button--small" onClick={() => { setIds([]); setOpened(false); }}>Clear selection</button>}
      </Explained>}
      <span>{ids.length} of 2 selected</span></div>
    {opened && ids[0] && ids[1] && <SavedPair left={ids[0]} right={ids[1]} />}
  </details>;
}

function SavedPair({ left, right }: { left: string; right: string }) {
  const first = useQuery(evidenceQuery("comparisons", left));
  const second = useQuery(evidenceQuery("comparisons", right));
  const firstSearch = useQuery(evidenceQuery("searches", first.data?.search_id ?? ""));
  const secondSearch = useQuery(evidenceQuery("searches", second.data?.search_id ?? ""));
  if (first.isError || second.isError) return <ErrorState error={first.error ?? second.error} retry={() => {
    if (first.isError) void first.refetch();
    if (second.isError) void second.refetch();
  }} />;
  if (!first.data || !second.data) return <Loading label="Loading both saved attempts" />;
  const a = variables(first.data, firstSearch.data);
  const b = variables(second.data, secondSearch.data);
  const keys = Object.keys(a) as (keyof typeof a)[];
  return <section className="kb-stack" aria-label="Comparison of two saved attempts">
    <h3>Compare saved attempts</h3>
    {(firstSearch.isLoading || secondSearch.isLoading) && <Loading label="Loading retrieval settings" />}
    {(firstSearch.isError || secondSearch.isError) && <ErrorState error={firstSearch.error ?? secondSearch.error} />}
    <Table label="Changed variables" headings={["Variable", `Attempt ${short(left)}`, `Attempt ${short(right)}`, "Comparison"]}>
      {keys.map(key => {
        const unknown = a[key] === "Unavailable" || b[key] === "Unavailable";
        return <tr key={key} data-selected={!unknown && a[key] !== b[key]}>
          <th scope="row">{key}</th><td>{a[key]}</td><td>{b[key]}</td><td>{unknown ? "Unavailable" : a[key] !== b[key] ? "Changed" : "Same"}</td></tr>;
      })}
    </Table>
    <div className="kb-two">{[first.data, second.data].map(comparison =>
      <Compact key={comparison.id} comparison={comparison} />)}</div>
  </section>;
}

function Compact({ comparison }: { comparison: Comparison }) {
  return <article className="kb-answer">
    <h4><Link to={knowledgePath("comparisons", comparison.id)}>Attempt {short(comparison.id)}</Link></h4>
    <p>{modelTitle(comparison.preview.model)} · {stateTitle[comparison.state]}</p>
    {comparison.arms.length === 0 && <Empty title="No output was saved" />}
    {comparison.arms.map(arm => <div key={arm.name}><h4>{armTitle[arm.name]} · {stateTitle[arm.state]}</h4>
      <Text>{arm.output || "No answer text was returned."}</Text></div>)}
  </article>;
}
