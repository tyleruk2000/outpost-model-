import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Explained } from "../../../components/ControlHelp";
import { Link } from "react-router";
import { ErrorState, Loading } from "../../../components/StateViews";
import { formatCount } from "../../../components/format";
import { guideHref } from "../../../content/guideSlugs";
import { typeLabel } from "../../../api/tokeniserQueries";
import { useMicroscopeSelection, type MicroscopeSelection, type MicroscopeSelectionPair } from "../selection";
import { usePlaybackReadiness } from "../timeline/readiness";
import type { PlaybackFrame } from "../timeline/useSavedPlayback";
import { CameraControls, EmbeddingPlot, homeCamera, type Dimension } from "./EmbeddingPlot";
import {
  exportProjection, matchesPiece, maxFrames, pieceLabel, ProjectionError, readToken,
  type Frame, type Receipt, type SavedSource, type Spread, type TokenEvidence, type TokenPiece,
} from "./embeddingsApi";
import { useProjectionSession } from "./useProjectionSession";
import "./embeddings.css";

export type SavedStepChoice = Readonly<{ step: number; label: string }>;
type Props = {
  availableSteps: readonly SavedStepChoice[];
  onPrivateRefusal?: (value: boolean) => void;
  onReopen?: (step: number) => void;
  pinStep?: (step: number, signal: AbortSignal) => Promise<MicroscopeSelection>;
  openTensorRow?: (source: SavedSource, tokenId: number) => void;
  workspace: {
    visit: symbol;
    checking: boolean;
    invalid: boolean;
    onFrames: (frames: readonly PlaybackFrame[] | undefined) => void;
    pause: () => void;
  };
};
const basePoints = 384;
const groupLimit = 16;
const pageSize = 12;
const reopenCodes = new Set(["checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "model_state_identity_mismatch"]);

function formatAxis(value: number): string {
  return value === 0 ? "0" : Number(value.toPrecision(5)).toString();
}

/** A plain reading of the map beside it, in terms of the selected save (server: inspect/model_projections_math.py). */
function MapReading({ width, dimension, spread }: { width: number; dimension: Dimension; spread: number | null }) {
  const directions = dimension === 2 ? "two directions, PC 1 and PC 2," : "three directions, PC 1 to PC 3,";
  const kept = spread === null ? undefined : (spread * 100).toLocaleString("en-GB", { maximumFractionDigits: 2 });
  return <p className="embeddings-caption embeddings-reading">
    <strong>How to read this map.</strong> Each dot is one token: its row of {formatCount(width)} learned numbers,
    {" "}flattened onto the {directions} along which the reference save’s rows differ most.
    {kept !== undefined && <> These directions keep {kept}% of this save’s spread around its own average; the rest
      {" "}lies in directions the picture leaves out.</>}
    {" "}Dots close together have similar rows along these directions only. A position has no meaning of its own,
    {" "}and a cluster is not proof that the model treats those tokens alike.
  </p>;
}

function displaySpread(spread: Spread): string {
  return spread.fraction === null
    ? "No spread around this frame’s mean"
    : `${(spread.fraction * 100).toLocaleString("en-GB", { maximumFractionDigits: 2 })}% of this frame’s spread`;
}

function sourceFormat(source: SavedSource) {
  return source.format === "checkpoint" ? "Full checkpoint" : "Weights-only snapshot";
}

function TokenLabel({ piece }: { piece: TokenPiece }) {
  return <><span>ID {piece.id}</span> <code>{pieceLabel(piece)}</code></>;
}

function ExactCoordinates({ frame, dimension, rank, pieces, selected, onSelect, verify, canRead, busy }: {
  frame: Frame; dimension: Dimension; rank: number; pieces: readonly TokenPiece[]; selected: number | undefined;
  onSelect: (id: number) => void;
  verify: () => Promise<boolean>; canRead: () => boolean; busy: boolean;
}) {
  const [page, setPage] = useState(0);
  const count = Math.max(1, Math.ceil(pieces.length / pageSize));
  const current = Math.min(page, count - 1);
  const visible = pieces.slice(current * pageSize, (current + 1) * pageSize);
  async function changePage(next: number) {
    if (await verify() && canRead()) setPage(next);
  }
  if (!visible.length) return <p>No coordinates match this search.</p>;
  return <div className="embeddings-coordinate-table">
    <div className="embeddings-scroll" role="region" aria-label="Scroll raw projected coordinates" tabIndex={0}>
      <table className="data-table teaching-table">
        <caption>Raw projected coordinates</caption>
        <thead><tr><th scope="col">Saved token</th>{Array.from({ length: dimension }, (_, i) =>
          <th scope="col" key={i}>PC {i + 1}{i >= rank && " (unavailable)"}</th>)}</tr></thead>
        <tbody>{visible.map(piece => <tr key={piece.id} data-selected={piece.id === selected}>
          <th scope="row"><button className="button button--small" type="button" data-no-explain="selection" onClick={() => onSelect(piece.id)}
            aria-pressed={piece.id === selected}><TokenLabel piece={piece} /></button></th>
          {frame.coordinates[piece.id]!.slice(0, dimension).map((coordinate, i) => <td key={i}>{coordinate}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
    <div className="embeddings-controls">
      <button type="button" className="button button--small" data-no-explain="paging" disabled={busy || !current}
        onClick={() => void changePage(current - 1)}>Previous rows</button>
      <span role="status">Page {current + 1} of {count}</span>
      <button type="button" className="button button--small" data-no-explain="paging" disabled={busy || current + 1 >= count}
        onClick={() => void changePage(current + 1)}>Next rows</button>
    </div>
  </div>;
}

function SavedToken({ evidence, receipt, title, openRow, verify, canRead, busy }: {
  evidence: TokenEvidence; receipt: Receipt; title: (step: number) => string;
  openRow?: (source: SavedSource, tokenId: number) => void;
  verify: () => Promise<boolean>; canRead: () => boolean; busy: boolean;
}) {
  const [rowsOpen, setRowsOpen] = useState<ReadonlySet<number>>(() => new Set());
  async function toggleRow(step: number) {
    const wasOpen = rowsOpen.has(step);
    if (!wasOpen && (!await verify() || !canRead())) return;
    setRowsOpen(current => {
      const next = new Set(current);
      if (wasOpen) next.delete(step);
      else next.add(step);
      return next;
    });
  }
  return <section className="embeddings-token-evidence">
    <h3>Saved row for ID {evidence.token_id}</h3>
    <p><TokenLabel piece={receipt.pieces[evidence.token_id]!} /> selects row {evidence.token_id} of <code>{evidence.tensor}</code>.
      Cosine is measured in all {receipt.shape[1]} native dimensions. Cosine zero means perpendicular numerical directions.</p>
    <div className="embeddings-frame-grid">
      {evidence.frames.map(frame => <article className="embeddings-card" key={frame.source.step}>
        <h4>{title(frame.source.step)}</h4>
        <p>{sourceFormat(frame.source)} · Row norm {formatAxis(frame.norm)}</p>
        {openRow && <button type="button" className="button button--small" data-no-explain="navigation" disabled={busy}
          onClick={() => openRow(frame.source, evidence.token_id)}>Open saved tensor row {evidence.token_id} at step {frame.source.step}</button>}
        <button type="button" className="button button--small" disabled={busy} data-no-explain="disclosure"
          aria-expanded={rowsOpen.has(frame.source.step)} onClick={() => void toggleRow(frame.source.step)}>
          {rowsOpen.has(frame.source.step) ? "Hide" : "Show"} all {frame.row.length} saved values
        </button>
        {rowsOpen.has(frame.source.step) && <div className="embeddings-scroll embeddings-scroll--values" role="region" tabIndex={0}
            aria-label={`Scroll native row at step ${frame.source.step}`}>
            <table className="data-table teaching-table">
              <caption>Native row at step {frame.source.step}</caption>
              <thead><tr><th scope="col">Column</th><th scope="col">Saved value</th></tr></thead>
              <tbody>{frame.row.map((value, index) => <tr key={index}><th scope="row">{index}</th><td>{value}</td></tr>)}</tbody>
            </table>
        </div>}
        <h4>Nearest neighbours</h4>
        {frame.cosine_defined ? <>
          <p>{frame.returned} shown of {frame.scored} scored, from {frame.candidates} other IDs.
            {frame.undefined > 0 && ` ${frame.undefined} had undefined cosine.`} Equal scores are ordered by lower ID.</p>
          {frame.neighbours.length > 0 ? <ol className="embeddings-neighbours">{frame.neighbours.map(item =>
            <li key={item.token_id}><TokenLabel piece={receipt.pieces[item.token_id]!} /> <span>{item.cosine}</span></li>)}</ol>
            : <p>There are no other rows with a defined cosine.</p>}
        </> : <p>Cosine is undefined for this zero row. None of the {frame.candidates} other IDs can be ranked against it.</p>}
      </article>)}
    </div>
  </section>;
}

function launchDownload(blob: Blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "saved-embedding-coordinates.json";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

function EmbeddingEvidence({ receipt, pair, title, service, openTensorRow, pause, revealed }: {
  receipt: Receipt; pair: MicroscopeSelectionPair; title: (step: number) => string;
  service: ReturnType<typeof useProjectionSession>; openTensorRow: Props["openTensorRow"];
  pause: () => void;
  revealed: boolean;
}) {
  const [dimension, setDimension] = useState<Dimension>(2);
  const [camera, setCamera] = useState(homeCamera);
  const [selected, setSelected] = useState<number>();
  const [query, setQuery] = useState("");
  const [groups, setGroups] = useState<readonly ReadonlySet<number>[]>(() => [new Set(), new Set()]);
  const [tableOpen, setTableOpen] = useState(false);
  const [methodOpen, setMethodOpen] = useState(false);
  const [observation, setEvidence] = useState<{ identity: string; value: TokenEvidence }>();
  const [expanded, setExpanded] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const opener = useRef<HTMLButtonElement>(null);
  const tokenAttempt = useRef(0);
  const tableAttempt = useRef(0);
  const graphHelp = useId();
  const dialogTitle = useId();
  const active = pair.primary.step;
  const activeFrame = receipt.frames.find(frame => frame.source.step === active)!;
  const other = receipt.frames.find(frame => frame.source.step === pair.comparison?.step);
  const shownFrames = other ? [activeFrame, other] : [activeFrame];
  const identity = shownFrames.map(frame => frame.source.revision).join(":");
  const latestIdentity = useRef(identity);
  latestIdentity.current = identity;
  const evidence = observation?.identity === identity ? observation.value : undefined;
  const radius = dimension === 2 ? receipt.radius_2d : receipt.radius_3d;
  const visible = useMemo(() => {
    const count = receipt.shape[0];
    const ids = new Set<number>(count <= basePoints ? receipt.pieces.map(piece => piece.id)
      : Array.from({ length: basePoints }, (_, i) => Math.floor(i * (count - 1) / (basePoints - 1))));
    for (const group of groups) for (const id of group) ids.add(id);
    if (selected !== undefined) ids.add(selected);
    return [...ids].sort((a, b) => a - b);
  }, [groups, receipt.pieces, receipt.shape, selected]);
  const matching = useMemo(() => receipt.pieces.filter(piece => matchesPiece(piece, query)), [query, receipt.pieces]);

  useEffect(() => {
    if (!revealed && dialog.current?.open) dialog.current.close();
  }, [revealed]);

  async function changeDimension(next: Dimension) {
    if (next === dimension || service.claiming) return;
    pause();
    if (await service.verify() && service.canRead()) { setDimension(next); setCamera(homeCamera); }
  }

  async function select(id: number) {
    if (service.claiming) return;
    pause();
    const attempt = ++tokenAttempt.current;
    setEvidence(undefined);
    const reply = await service.claim((ticket, currentReceipt, signal) =>
      readToken(ticket, currentReceipt, pair.primary.confirmPrivate, id, shownFrames.map(frame => frame.source), signal));
    if (reply && tokenAttempt.current === attempt && latestIdentity.current === identity && service.canRead()) {
      setSelected(id);
      setEvidence({ identity, value: reply });
    }
  }

  async function verifyReveal() {
    pause();
    return service.verify();
  }

  async function showCoordinates() {
    const attempt = ++tableAttempt.current;
    if (await verifyReveal() && tableAttempt.current === attempt && service.canRead()) setTableOpen(true);
  }

  function groupChange(groupIndex: number, id: number, add: boolean) {
    setGroups(current => current.map((group, index) => {
      if (index !== groupIndex || (add && group.size >= groupLimit)) return group;
      const next = new Set(group);
      if (add) next.add(id);
      else next.delete(id);
      return next;
    }));
  }

  async function expand() {
    pause();
    if (!await service.verify() || !service.canRead()) return;
    setExpanded(true);
    dialog.current?.showModal();
  }

  async function save() {
    pause();
    const blob = await service.claim((ticket, currentReceipt, signal) =>
      exportProjection(ticket, currentReceipt, pair.primary.confirmPrivate, signal));
    if (blob && service.canRead()) launchDownload(blob);
  }

  function charts(id: string) {
    return <div className="embeddings-frame-grid">
      {shownFrames.map(frame => <figure className="embeddings-chart" key={frame.source.step}>
        <figcaption>
          <strong>{title(frame.source.step)}</strong>
          <span>{sourceFormat(frame.source)} · {displaySpread(dimension === 2 ? frame.spread_2d : frame.spread_3d)}</span>
        </figcaption>
        <EmbeddingPlot frame={frame} label={title(frame.source.step)} dimension={dimension} radius={radius}
          visible={visible} pieces={receipt.pieces} selected={selected} groups={groups} activeAxes={receipt.basis.rank}
          camera={camera} controlsId={id} onCamera={setCamera} onSelect={id => void select(id)} />
      </figure>)}

    </div>;
  }

  const cameraHelp = dimension === 3
    ? "With the map focused, use arrow keys to rotate. Shift with an arrow key pans. Plus and minus zoom. Home resets."
    : "With the map focused, use arrow keys to pan. Plus and minus zoom. Home resets.";
  return <div className="embeddings-results">
    <dl className="embeddings-facts">
      <div><dt>Fixed reference</dt><dd>{title(receipt.reference.step)}</dd></div>
      <div><dt>Reference revision</dt><dd><code>{receipt.reference.revision}</code></dd></div>
      <div><dt>Native shape</dt><dd>{formatCount(receipt.shape[0])} × {formatCount(receipt.shape[1])}</dd></div>
    </dl>
    <p role="status">Active frame: {title(active)}</p>
    <div className="embeddings-controls">
      <div className="embeddings-controls" role="group" aria-label="Map dimensions">
        {([2, 3] as const).map(value => <button key={value} type="button" className="button button--small" data-no-explain="view"
          aria-pressed={value === dimension} disabled={service.claiming} onClick={() => void changeDimension(value)}>{value}D</button>)}
      </div>
      <button ref={opener} type="button" className="button button--small" data-no-explain="disclosure" disabled={service.claiming}
        onClick={() => void expand()}>Expand embedding map</button>
      {service.claiming && <span role="status">Checking saved evidence…</span>}
    </div>
    <p id={graphHelp} className="embeddings-caption">{cameraHelp} The numeric table gives each point without the camera.</p>
    <CameraControls dimension={dimension} camera={camera} onChange={setCamera} />
    {charts(graphHelp)}
    <MapReading width={receipt.shape[1]} dimension={dimension} spread={(dimension === 2 ? activeFrame.spread_2d : activeFrame.spread_3d).fraction} />
    <p className="embeddings-caption">{formatCount(visible.length)} of {formatCount(receipt.shape[0])} fitted IDs shown.
      {receipt.shape[0] > basePoints && " Base points are evenly spaced by ID. Selected and grouped IDs are added."}
      {" "}{radius > 0 ? `Common radius ${formatAxis(radius)}.` : "The projected values are all zero. The chart uses a one-unit view."}
      {receipt.basis.rank < dimension && ` This reference has only ${receipt.basis.rank} available directions for this view.`}</p>
    <dialog ref={dialog} className="embeddings-dialog" aria-labelledby={dialogTitle} onClose={() => {
      setExpanded(false);
      opener.current?.focus();
    }}>
      <header className="embeddings-controls">
        <h3 id={dialogTitle}>Expanded embedding map</h3>
        <button type="button" className="button" data-no-explain="disclosure" autoFocus onClick={() => dialog.current?.close()}>Close expanded map</button>
      </header>
      {expanded && <>
        <p id={`${graphHelp}-expanded`}>{cameraHelp}</p>
        <CameraControls dimension={dimension} camera={camera} onChange={setCamera} />
        {charts(`${graphHelp}-expanded`)}
      </>}
    </dialog>
    <div className="embeddings-card embeddings-token-picker">
      <Explained id="microscope.embeddings.find">
        {control => <label className="field">
          <span className="field__label">Find a token</span>
          <input {...control} type="search" className="field__input" value={query}
            placeholder="Text, ID or bytes" onChange={event => {
              tableAttempt.current += 1;
              setTableOpen(false);
              setQuery(event.target.value);
            }} />
        </label>}
      </Explained>
      <p role="status">{formatCount(matching.length)} matching IDs{matching.length > 8 ? ", first eight below" : ""}.</p>
      <div className="embeddings-controls" role="group" aria-label="Matching token IDs">
        {matching.slice(0, 8).map(piece => <button type="button" className="button button--small" data-no-explain="selection" key={piece.id}
          aria-label={`Select token ID ${piece.id}, ${pieceLabel(piece)}`} aria-pressed={selected === piece.id}
          disabled={service.claiming} onClick={() => void select(piece.id)}><TokenLabel piece={piece} /></button>)}
      </div>
      {selected !== undefined && <>
        <p>Selected <TokenLabel piece={receipt.pieces[selected]!} /></p>
        {!evidence && <Explained action="microscope.embeddings.read_token">
          {control => <button {...control} type="button" className="button button--small" disabled={service.claiming}
            onClick={() => void select(selected)}>Read this token at the active frame</button>}
        </Explained>}
      </>}
      <div className="embeddings-frame-grid">
        {groups.map((group, index) => <div className="embeddings-card embeddings-group" key={index}>
          <h4><span className="embeddings-group__mark" data-group={index} aria-hidden="true" />Group {index + 1}</h4>
          <button type="button" className="button button--small" data-no-explain="view"
            disabled={selected === undefined || group.has(selected) || group.size >= groupLimit}
            onClick={() => selected !== undefined && groupChange(index, selected, true)}>Add selected token to group {index + 1}</button>
          {group.size > 0 && <ul>{[...group].map(id => <li key={id}><TokenLabel piece={receipt.pieces[id]!} />{" "}
            <button type="button" className="button button--small" data-no-explain="view" aria-label={`Remove ID ${id} from group ${index + 1}`}
              onClick={() => groupChange(index, id, false)}>Remove</button></li>)}</ul>}
        </div>)}
      </div>
    </div>
    {evidence && <SavedToken key={`${evidence.token_id}:${active}`} evidence={evidence} receipt={receipt} title={title}
      verify={verifyReveal} canRead={service.canRead} busy={service.claiming}
      openRow={openTensorRow ? (source, id) => {
        pause();
        void service.verify().then(valid => { if (valid && service.canRead()) openTensorRow(source, id); });
      } : undefined} />}
    <div className="embeddings-controls">
      <button type="button" className="button button--small" aria-expanded={tableOpen} disabled={service.claiming} data-no-explain="disclosure"
        onClick={() => {
          if (tableOpen) { setTableOpen(false); return; }
          void showCoordinates();
        }}>{tableOpen ? "Hide raw coordinates" : "Show raw coordinates"}</button>
      <Explained action="microscope.embeddings.download">
        {control => <button {...control} type="button" className="button button--small" disabled={service.claiming}
          onClick={() => void save()}>Download coordinates as JSON</button>}
      </Explained>
    </div>
    {pair.primary.confirmPrivate && <p className="embeddings-caption">A download includes values from this private model.</p>}
    {tableOpen && <ExactCoordinates key={query} frame={activeFrame} dimension={dimension} rank={receipt.basis.rank} pieces={matching}
      selected={selected} onSelect={id => void select(id)} verify={verifyReveal} canRead={service.canRead} busy={service.claiming} />}
    <div className="embeddings-method">
      <button type="button" className="button button--small" data-no-explain="disclosure" aria-expanded={methodOpen} disabled={service.claiming}
        onClick={() => {
          if (methodOpen) { setMethodOpen(false); return; }
          void verifyReveal().then(valid => { if (valid && service.canRead()) setMethodOpen(true); });
        }}>How the map was calculated</button>
      {methodOpen && <>
        <p>Principal component analysis (PCA) finds directions with the most spread in the reference.
        The lab subtracts the reference mean and takes a dot product with each direction.
        Axes PC 1, PC 2 and PC 3 use that same reference at every frame.
        Screen distance loses information from the full rows. A rotated camera can shorten apparent distance further.</p>
      <p>Reference rank {receipt.basis.rank}. {receipt.basis.tied_blocks.length > 0
        ? "Nearly equal directions use a fixed orientation chosen from the native columns."
        : "The displayed directions have no tied group at the reference tolerance."}</p>
      <p>Frozen {typeLabel(receipt.tokeniser.type)} tokeniser <code>{receipt.tokeniser.id}</code>
        {" "}· <code>{receipt.tokeniser.sha256}</code></p>
      <ul className="embeddings-evidence-sources">{receipt.frames.map(frame => <li key={frame.source.step}>
        {title(frame.source.step)} · {sourceFormat(frame.source)} · <code>{frame.source.revision}</code>
      </li>)}</ul>
        <p>The shared scale, raw coordinates and reference directions are in the download.
          Point movement alone does not establish a relationship between meanings.</p>
      </>}
    </div>
  </div>;
}

function contains(receipt: Receipt, selection: MicroscopeSelection): boolean {
  return receipt.frames.some(({ source }) => source.run_id === selection.runId &&
    source.step === selection.step && source.revision === selection.revision);
}

/**
 * The last map of public saves after the lab's analysis expired: the coordinates already
 * in this page, drawn in 2D from the start. Nothing here asks the lab for more, so
 * tokens, raw coordinates and the download wait for a new analysis.
 */
function KeptMap({ receipt, pair, title }: { receipt: Receipt; pair: MicroscopeSelectionPair; title: (step: number) => string }) {
  const [camera, setCamera] = useState(homeCamera);
  const help = useId();
  const shownFrames = receipt.frames.filter(frame => frame.source.step === pair.primary.step || frame.source.step === pair.comparison?.step);
  const count = receipt.shape[0];
  const visible = useMemo(() => count <= basePoints ? receipt.pieces.map(piece => piece.id)
    : Array.from({ length: basePoints }, (_, i) => Math.floor(i * (count - 1) / (basePoints - 1))), [count, receipt.pieces]);
  return <div className="embeddings-results">
    <p id={help} className="embeddings-caption">With the map focused, use arrow keys to pan. Plus and minus zoom. Home resets.</p>
    <CameraControls dimension={2} camera={camera} onChange={setCamera} />
    <div className="embeddings-frame-grid">
      {shownFrames.map(frame => <figure className="embeddings-chart" key={frame.source.step}>
        <figcaption><strong>{title(frame.source.step)}</strong>
          <span>{sourceFormat(frame.source)} · {displaySpread(frame.spread_2d)}</span></figcaption>
        <EmbeddingPlot frame={frame} label={title(frame.source.step)} dimension={2} radius={receipt.radius_2d} visible={visible}
          pieces={receipt.pieces} selected={undefined} groups={[]} activeAxes={receipt.basis.rank} camera={camera} controlsId={help}
          onCamera={setCamera} onSelect={() => undefined} />
      </figure>)}
    </div>
  </div>;
}

function WorkspaceProjection({ workspace, pair, receipt, service, title, openTensorRow }: {
  workspace: Props["workspace"];
  pair: MicroscopeSelectionPair;
  receipt: Receipt;
  service: ReturnType<typeof useProjectionSession>;
  title: (step: number) => string;
  openTensorRow: Props["openTensorRow"];
}) {
  const [verifiedVisit, setVerifiedVisit] = useState(workspace.visit);
  const checkingVisit = useRef<symbol | undefined>(undefined);
  const latestVisit = useRef(workspace.visit);
  latestVisit.current = workspace.visit;
  const valid = verifiedVisit === workspace.visit;
  usePlaybackReadiness(!workspace.checking && valid ? "ready" : "pending");
  useEffect(() => {
    if (workspace.checking || valid || service.claiming || checkingVisit.current !== undefined) return;
    const visit = workspace.visit;
    checkingVisit.current = visit;
    void service.verify().then(checked => {
      checkingVisit.current = undefined;
      if (checked && latestVisit.current === visit && service.canRead()) setVerifiedVisit(visit);
    });
  }, [workspace.checking, workspace.visit, valid, service.claiming]);
  return <>
    {!workspace.checking && !valid && <Loading label="Checking the selected embedding frame" />}
    <div hidden={workspace.checking || !valid}>
      <EmbeddingEvidence receipt={receipt} pair={pair} title={title} service={service} openTensorRow={openTensorRow} pause={workspace.pause}
        revealed={!workspace.checking && valid} />
    </div>
  </>;
}

function SelectedEmbeddings({ pair, availableSteps, onPrivateRefusal, onReopen, pinStep, openTensorRow, workspace }:
  Props & { pair: MicroscopeSelectionPair }) {
  const service = useProjectionSession(pair, onPrivateRefusal, pinStep);
  const [reference, setReference] = useState(pair.primary.step);
  const [extras, setExtras] = useState<readonly number[]>([]);
  const [analysedSteps, setAnalysedSteps] = useState<readonly number[]>();
  const [additional, setAdditional] = useState("");
  const active = service.status.phase === "pinning" || service.status.phase === "working" || service.status.phase === "ready";
  const cancellation = service.status.phase === "cancelling" ? service.status : undefined;
  const locked = active || cancellation !== undefined;
  const availableChoice = [...new Set([pair.primary.step, ...(pair.comparison ? [pair.comparison.step] : []), reference, ...extras])]
    .sort((a, b) => a - b);
  const chosen = analysedSteps && locked ? analysedSteps : availableChoice;
  const receipt = service.status.phase === "ready" ? service.status.receipt : undefined;
  const coherent = !receipt || (contains(receipt, pair.primary) && (!pair.comparison || contains(receipt, pair.comparison)));
  const lastKept = service.status.phase === "idle" ? service.status.kept : undefined;
  // Only while every frame is still a listed save, the selection is among them and the lab still allows reading.
  const kept = lastKept && !pair.primary.confirmPrivate && contains(lastKept, pair.primary) &&
    (!pair.comparison || contains(lastKept, pair.comparison)) &&
    lastKept.frames.every(({ source }) => availableSteps.some(choice => choice.step === source.step)) && service.canRead()
    ? lastKept : undefined;
  const { onFrames, checking, invalid } = workspace;
  const title = (step: number) => availableSteps.find(option => option.step === step)?.label ??
    (step === 0 ? "Before training — saved step 0" : `Saved step ${formatCount(step)}`);
  const missing = chosen.filter(step => !availableSteps.some(choice => choice.step === step));
  const adding = availableSteps.filter(choice => !chosen.includes(choice.step));
  const failedStep = service.status.phase === "error" && service.status.error instanceof ProjectionError && reopenCodes.has(service.status.error.code)
    ? service.status.error.step : undefined;
  const canReopen = failedStep !== undefined && (analysedSteps ?? chosen).includes(failedStep) &&
    (onReopen !== undefined || (failedStep !== pair.primary.step && failedStep !== pair.comparison?.step));
  useEffect(() => {
    if (missing.length && active) void service.clear("A chosen saved step is unavailable. Refresh the steps before analysing again.");
  }, [missing.length, active]);
  useEffect(() => {
    if (invalid && active) {
      void service.clear("A selected saved step is unavailable. Check the saved steps before analysing again.");
    } else if (!checking && active && (!coherent || !chosen.includes(pair.primary.step) ||
      (pair.comparison !== undefined && !chosen.includes(pair.comparison.step)))) {
      void service.clear("This selection is outside the checked embedding frames. Analyse the chosen saves to start a new view.");
    }
  }, [invalid, checking, active, coherent, chosen, pair]);
  useEffect(() => {
    onFrames(receipt && coherent && !missing.length && service.canRead()
      ? receipt.frames.map(({ source }) => ({ step: source.step, format: source.format, revision: source.revision })) : undefined);
    return () => onFrames(undefined);
  }, [onFrames, receipt, coherent, missing.length]);
  usePlaybackReadiness(receipt && coherent && !missing.length ? undefined : checking ||
    service.status.phase === "working" || service.status.phase === "pinning" ? "pending" :
    service.status.phase === "error" || service.status.phase === "cancelling" || !coherent ? "failed" : "ready");
  return <>
    <div className="embeddings-card embeddings-selection">
      <Explained id="microscope.embeddings.reference">
        {control => <label className="field">
          <span className="field__label">Reference saved step</span>
          <select {...control} className="field__input" value={reference} disabled={locked}
            onChange={event => setReference(Number(event.target.value))}>
            {!availableSteps.some(choice => choice.step === reference) &&
              <option value={reference}>Reference step {reference} unavailable</option>}
            {availableSteps.map(choice => <option key={choice.step} value={choice.step}>{choice.label}</option>)}
          </select>
        </label>}
      </Explained>
      <p>Analyses include every token in up to four chosen saves. The reference stays fixed for those frames.</p>
      <details>
        <summary>Embedding analysis limits</summary>
        <p>Each table can have up to 4,096 vocabulary rows, 384 numbers per row and 524,288 numbers in total.
          The reference calculation can use up to 134,217,728 multiply-and-add operations.
          A smaller vocabulary or narrower model reduces the work.</p>
      </details>
      <div className="embeddings-controls">
        <ul className="embeddings-step-list" aria-label="Chosen saves">{chosen.map(step => <li key={step}>
          {title(step)}{step === reference && " (reference)"}
          {extras.includes(step) && <button className="button button--small" type="button" data-no-explain="selection" disabled={locked}
            aria-label={`Remove step ${step} from playback`} onClick={() => setExtras(current => current.filter(item => item !== step))}>Remove</button>}
        </li>)}</ul>
      </div>
      {!!adding.length && <div className="embeddings-controls">
        <Explained id="microscope.embeddings.frame">
          {control => <label className="embeddings-field">
            <span>Another saved frame</span>
            <select {...control} className="field__input" value={additional} disabled={locked || chosen.length >= maxFrames}
              onChange={event => setAdditional(event.target.value)}>
              <option value="">Choose a saved step</option>
              {adding.map(choice => <option key={choice.step} value={choice.step}>{choice.label}</option>)}
            </select>
          </label>}
        </Explained>
        <button type="button" className="button button--small" data-no-explain="selection"
          disabled={locked || chosen.length >= maxFrames || !adding.some(choice => String(choice.step) === additional)}
          onClick={() => { setExtras(current => [...current, Number(additional)]); setAdditional(""); }}>Add frame</button>
      </div>}
      {missing.length > 0 && <p role="alert">Unavailable saved steps: {missing.join(", ")}. Choose a saved reference or remove the missing extra.</p>}
      {chosen.length > maxFrames && <p role="alert">Choose no more than four saved steps.</p>}
      <div className="embeddings-controls">
        <Explained action="microscope.embeddings.analyse">
          {control => <button {...control} type="button" className="button button--primary" disabled={locked || missing.length > 0 || chosen.length > maxFrames}
            onClick={() => { setAnalysedSteps(chosen); void service.start(reference, chosen); }}>Analyse saved embeddings</button>}
        </Explained>
        {active && <Explained action="microscope.embeddings.clear">
          {control => <button {...control} type="button" className="button" onClick={() =>
            void service.clear(service.status.phase === "ready" ? "Analysis cleared." : "The analysis was cancelled.")}>
            {service.status.phase === "ready" ? "Clear analysis" : "Cancel analysis"}
          </button>}
        </Explained>}
      </div>
    </div>
    {service.status.phase === "idle" && service.status.notice && <p role="status">{service.status.notice}</p>}
    {service.status.phase === "pinning" && <Loading label="Checking selected saved revisions" />}
    {service.status.phase === "working" && <Loading label={service.status.working.phase === "reading"
      ? `Reading saved frame ${service.status.working.ordinal ?? ""} of ${service.status.working.total ?? chosen.length}`
      : service.status.working.phase === "calculating" ? "Calculating fixed reference directions" : "Starting the analysis"} />}
    {cancellation && (cancellation.error
      ? <ErrorState error={new Error("The lab has not confirmed that the analysis stopped.")}
        retry={() => void service.clear(cancellation.notice)} />
      : <Loading label="Cancelling saved embedding analysis" />)}
    {service.status.phase === "error" && <>
      <ErrorState error={service.status.error} />
      {canReopen && <Explained action="microscope.saved.reopen">
        {control => <button {...control} type="button" className="button button--small" onClick={() => {
          service.reopen(failedStep);
          onReopen?.(failedStep);
        }}>{`Reopen saved step ${failedStep}`}</button>}
      </Explained>}
    </>}
    {kept && <KeptMap receipt={kept} pair={pair} title={title} />}
    {receipt && !missing.length && coherent && <WorkspaceProjection workspace={workspace} receipt={receipt} pair={pair}
      title={title} service={service} openTensorRow={openTensorRow} />}
  </>;
}

export function EmbeddingsPanel(props: Props) {
  const pair = useMicroscopeSelection();
  const heading = useId();
  const scope = pair ? JSON.stringify([pair.primary.runId, pair.primary.confirmPrivate]) : undefined;
  return <section className="embeddings-panel" aria-labelledby={heading}>
    <header>
      <h2 id={heading}>Embedding maps</h2>
      <p>Every token ID selects a row of learned numbers. Each point is one saved token seen along two or three directions.
        A Character token holds one code point. A Whole-word token can hold a word. A Byte-pair token can hold one byte or several joined bytes.</p>
      <Link to={guideHref("docs/inspect-embedding-movement.md")}>Watch saved embedding rows change from the terminal</Link>
    </header>
    {pair ? <SelectedEmbeddings key={scope} {...props} pair={pair} />
      : <p>Choose and verify saved weights to open an embedding map.</p>}
  </section>;
}
