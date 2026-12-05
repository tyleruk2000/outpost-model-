import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { DatasetInfo } from "../../api/types";
import { charCount, formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import type { SourcePage, SourceSplit } from "../tokenisers/tokeniserOriginModel";
import { DatasetSplitHelp, splitMeaning } from "./DatasetTeaching";

const MAX_CHARACTERS = 100_000;
// The saved-data endpoint serves 512 code points per page until the last page.
const PAGE_CHARACTERS = 512;
// The same cursor length cap as the saved-data endpoint's query parameter.
const MAX_CURSOR_LENGTH = 512;
type ReadState = { kind: "loading"; loaded: number } | { kind: "error"; error: unknown }
  | { kind: "ready"; training: string; validation: string };

async function readSplit(datasetId: string, split: SourceSplit, expected: number,
  signal: AbortSignal, onProgress: (loaded: number) => void): Promise<string> {
  const chunks: string[] = [];
  const cursors = new Set<string>();
  const params = new URLSearchParams({ split });
  let loaded = 0;
  for (;;) {
    signal.throwIfAborted();
    const page = await api.get<SourcePage>(`/api/datasets/${encodeURIComponent(datasetId)}/data?${params}`, { signal });
    signal.throwIfAborted();
    const length = Math.min(PAGE_CHARACTERS, expected - loaded);
    const more = loaded + length < expected;
    const cursor = page?.next;
    const validCursor = more
      ? typeof cursor === "string" && cursor.length > 0 && cursor.length <= MAX_CURSOR_LENGTH && !cursors.has(cursor)
      : cursor === null;
    if (page?.start !== loaded || typeof page.text !== "string"
      || page.text.length > length * 2 || charCount(page.text) !== length || !validCursor) {
      throw new Error("The lab could not verify the complete saved text. Try again or return to the pages.");
    }
    chunks.push(page.text);
    loaded += length;
    onProgress(loaded);
    if (cursor === null) return chunks.join("");
    cursors.add(cursor);
    params.set("cursor", cursor);
  }
}

function SplitText({ split, count, text }: { split: SourceSplit; count: number; text: string }) {
  const title = useId();
  const name = split === "train" ? "training" : "validation";
  const heading = split === "train" ? "Training text" : "Validation text";
  return <section className="data-viewer__results" aria-labelledby={title}>
    <div className="context-help-row">
      <h3 className="section__title" id={title}>{heading}</h3>
      <DatasetSplitHelp term={heading} />
    </div>
    <p className="section__note">{splitMeaning[split]}</p>
    <p className="section__note"><span className="num">{formatCount(count)}</span> {count === 1 ? "character" : "characters"}</p>
    {count === 0
      ? <p className="section__note">The {name} split is empty.</p>
      : <pre className="data-viewer__text" tabIndex={0} aria-label={`All saved ${name} text`}>{text}</pre>}
  </section>;
}

export function AllSavedText({ dataset, children }: { dataset: DatasetInfo; children: ReactNode }) {
  const [state, setState] = useState<ReadState | null>(null);
  const activeRead = useRef<AbortController | null>(null);
  const toggle = useRef<HTMLButtonElement>(null);
  const resultId = useId();
  const { id, train_chars: train, val_chars: validation } = dataset;
  const total = train + validation;
  const validCounts = Number.isSafeInteger(train) && Number.isSafeInteger(validation) && train >= 0 && validation >= 0;
  const canReadAll = validCounts && total <= MAX_CHARACTERS;
  const hasOutpostSource = dataset.sources?.some(source => source.type === "outpost_mcp" || source.type === "outpost");

  useEffect(() => () => activeRead.current?.abort(), []);

  async function readAll() {
    if (activeRead.current) return;
    const controller = new AbortController();
    activeRead.current = controller;
    const { signal } = controller;
    setState({ kind: "loading", loaded: 0 });
    try {
      // Read one page at a time so the other server reader remains available for browsing.
      const training = await readSplit(id, "train", train, signal, loaded => setState({ kind: "loading", loaded }));
      const heldBack = await readSplit(id, "val", validation, signal, loaded => setState({ kind: "loading", loaded: train + loaded }));
      if (!signal.aborted) setState({ kind: "ready", training, validation: heldBack });
    } catch (error) {
      if (!signal.aborted) setState({ kind: "error", error });
    } finally {
      if (activeRead.current === controller) activeRead.current = null;
    }
  }

  return <>
    {canReadAll ? <div className="data-viewer__buttons">
      <button ref={toggle} className="button" type="button" aria-expanded={state !== null} aria-controls={resultId} data-no-explain="view" onClick={() => {
        if (state) {
          activeRead.current?.abort();
          activeRead.current = null;
          setState(null);
        } else void readAll();
      }}>{state ? "Back to pages" : "Show all saved text"}</button>
    </div> : <p className="section__note">
      {validCounts ? `The whole view can show up to ${formatCount(MAX_CHARACTERS)} characters. This dataset contains ${formatCount(total)}.`
        : "The whole view needs saved character counts for both splits."}
      {" "}Read the pages below or <Link to="?view=export">open Export</Link>.
    </p>}
    <div className="data-viewer__pages" hidden={state !== null}>{children}</div>
    <div className="data-viewer__all-text" id={resultId} hidden={state === null}>
      {state && <p className="section__note">
        These are the prepared splits for this dataset, in their saved order.
        {" "}{hasOutpostSource
          ? "This view covers the Outpost text imported into this dataset. The Outpost library may contain more passages."
          : "The original sources may contain more text."}
      </p>}
      {state?.kind === "loading" && <Loading label={`Reading saved text · ${formatCount(state.loaded)} of ${formatCount(total)} characters`} />}
      {state?.kind === "error" && <ErrorState error={state.error} retry={() => {
        toggle.current?.focus();
        void readAll();
      }} />}
      {state?.kind === "ready" && <div className="data-viewer__all-splits">
        <SplitText split="train" count={train} text={state.training} />
        <SplitText split="val" count={validation} text={state.validation} />
      </div>}
    </div>
  </>;
}
