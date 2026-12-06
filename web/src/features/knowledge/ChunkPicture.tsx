import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { api } from "../../api/client";
import { ErrorState, Loading } from "../../components/StateViews";
import { firstTwoPassages, type Boundary } from "./cutPassages";

/** The opening of the training split, at most this many characters (the route's own limit is 4,096). */
const OPENING = 4096;
/** Characters of ordinary text shown on each side of the shared stretch. */
const CONTEXT = 72;

type Sample = { dataset_id: string; split: "train" | "val"; text: string; truncated: boolean };

const reason: Record<Boundary, string> = {
  paragraph: "at a paragraph break", whitespace: "at a word break", hard_limit: "at the size limit", record_end: "at the end of the text",
};

const openingQuery = (datasetId: string) => ({
  queryKey: ["knowledge", "opening", datasetId],
  // No abort signal: the server reads the opening in one of only two dataset-reader slots, and an aborted request
  // keeps its slot until the read ends. Letting a read finish and reusing it avoids taking the slot a preview needs.
  queryFn: () => api.get<Sample>(`/api/datasets/${encodeURIComponent(datasetId)}/sample?split=train&chars=${OPENING}`),
  staleTime: Infinity,
});

const tail = (text: string) => { const points = Array.from(text); return points.length > CONTEXT ? "…" + points.slice(-CONTEXT).join("") : text; };
const head = (text: string) => { const points = Array.from(text); return points.length > CONTEXT ? points.slice(0, CONTEXT).join("") + "…" : text; };

/**
 * Before any preview: the first two passages the chosen size and overlap would cut from the opening of the
 * dataset's training text, using the server's rule (cutPassages.ts), with the repeated characters marked.
 */
export function ChunkPicture({ datasetId, datasetName, size, overlap }: { datasetId: string; datasetName: string; size: number; overlap: number }) {
  const query = useQuery(openingQuery(datasetId));
  const pair = useMemo(() => query.data ? firstTwoPassages(query.data.text, size, overlap) : undefined, [query.data, size, overlap]);
  return <section className="kb-cut" aria-labelledby="kb-cut-title">
    <h3 id="kb-cut-title">How these settings cut your text</h3>
    {query.isPending && <Loading label="Reading the opening of the dataset" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {query.data && !query.data.text && <p className="section__note">This dataset’s training text is empty, so there is nothing to cut.</p>}
    {pair && query.data?.text && !pair.second && <p className="section__note">
      The opening of {datasetName}’s training text is {pair.first.end} characters, shorter than one passage, so there is no cut to show. Try a smaller chunk size.</p>}
    {pair?.second && <CutView first={pair.first} second={pair.second} overlap={overlap} />}
    {pair?.second && <p className="section__note">From the opening of {datasetName}’s training text, cut by the rule the lab uses when it prepares a snapshot.
      If the first document ends sooner, its passage ends there. Preview to see every passage.</p>}
  </section>;
}

function CutView({ first, second, overlap }: { first: ReturnType<typeof firstTwoPassages>["first"]; second: NonNullable<ReturnType<typeof firstTwoPassages>["second"]>; overlap: number }) {
  const total = Math.max(1, second.end);
  const x = (at: number) => 100 * at / total;
  const shared = Array.from(first.text).slice(second.start - first.start).join("");
  const firstOwn = Array.from(first.text).slice(0, second.start - first.start).join("");
  const secondOwn = Array.from(second.text).slice(overlap).join("");
  const label = overlap ? `Passage 1 covers characters 0 to ${first.end} and passage 2 covers ${second.start} to ${second.end}; ${overlap} characters are in both`
    : `Passage 1 covers characters 0 to ${first.end} and passage 2 covers ${second.start} to ${second.end}; none are in both`;
  return <div className="kb-stack">
    <svg className="kb-cut-map" viewBox="0 0 100 20" preserveAspectRatio="none" role="img" aria-label={label}>
      <rect x="0" y="1" width={x(first.end)} height="7" className="kb-cut-one" />
      <rect x={x(second.start)} y="12" width={x(second.end) - x(second.start)} height="7" className="kb-cut-two" />
      {overlap > 0 && <rect x={x(second.start)} y="0" width={Math.max(0.6, x(first.end) - x(second.start))} height="20" className="kb-cut-shared" />}
    </svg>
    <div className="kb-cut-legend" aria-hidden="true"><span className="kb-cut-key kb-cut-key--one">Passage 1</span>
      <span className="kb-cut-key kb-cut-key--two">Passage 2</span>{overlap > 0 && <span className="kb-cut-key kb-cut-key--shared">In both</span>}</div>
    <div className="kb-cut-texts">
      <p className="kb-cut-text kb-cut-text--one"><span className="kb-cut-name">Passage 1 ends</span>{tail(firstOwn)}{shared && <mark className="kb-mark kb-overlap">{shared}</mark>}</p>
      <p className="kb-cut-text kb-cut-text--two"><span className="kb-cut-name">Passage 2 starts</span>{shared && <mark className="kb-mark kb-overlap">{shared}</mark>}{head(secondOwn)}</p>
    </div>
    <p>Passage 1: characters 0–{first.end}, cut {reason[first.boundary]}. {overlap ?
      <>Passage 2 starts {overlap} characters before that cut and runs to {second.end}. The {overlap} marked characters, “{shared}”, are in both.</> :
      <>Passage 2 starts at that cut and runs to {second.end}, so no characters repeat.</>}</p>
  </div>;
}
