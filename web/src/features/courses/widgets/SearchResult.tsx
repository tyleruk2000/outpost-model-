/**
 * The person's saved word search (BM25) for a question: each kept passage's score as a
 * bar (the lab's `BarList`), and the top passage's text, read from the saved receipt and
 * its snapshot. Nothing is searched again.
 */
import { Link } from "react-router";
import { BarList } from "../../../components/BarList";
import { GlossedText } from "../../../components/GlossedText";
import { COMMON } from "../../../content/courses/strings";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { useSearchFor } from "../assistantData";

export function SearchResult({ question }: { question: string }) {
  const found = useSearchFor(question);
  if (found.isPending) return <Loading label="Finding your saved search" />;
  if (found.isError) return <ErrorState error={found.error} retry={() => void found.refetch()} />;
  if (!found.data) return <Empty title="No saved search for this question yet"
    hint={<GlossedText text={`In the Knowledge-base lab, search your snapshot by Word search (BM25) for “${question}”, then come back.`} terms={COMMON} />}
    action={<Link className="button" to="/knowledge">Open the Knowledge-base lab</Link>} />;
  const { search, snapshot } = found.data;
  const texts = new Map(snapshot.chunks.map(chunk => [chunk.id, chunk.text]));
  const kept = search.candidates.filter(candidate => search.selected_chunk_ids.includes(candidate.chunk_id));
  if (kept.length === 0) return <Empty title="No passage matched" hint="None of your question's words is in any passage, so word search ranked nothing." />;
  const top = texts.get(kept[0]!.chunk_id) ?? "";
  return <figure className="course-widget">
    <figcaption>Your word search for “{search.question}”: the {kept.length} passages it kept out of {search.candidate_count}, scored by BM25. A longer bar is a higher score in this search only.</figcaption>
    <BarList label="BM25 score of each kept passage" format={value => value.toFixed(2)}
      items={kept.map(candidate => ({ key: candidate.chunk_id, label: `Rank ${candidate.rank}: “${(texts.get(candidate.chunk_id) ?? "").replace(/\s+/g, " ").slice(0, 48)}…”`, value: candidate.score }))} />
    <p className="course-widget__note">The top passage, in full:</p>
    <blockquote className="course-quote course-quote--passage">{top}</blockquote>
    <Link to={`/knowledge/searches/${search.id}`}>Open this search in the Knowledge-base lab</Link>
  </figure>;
}
