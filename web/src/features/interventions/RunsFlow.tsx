/**
 * Section 4 of "Swap one activation": the three runs, drawn by the shared process flow from
 * `threeRunsFlow.ts`, with the layer and position controls that choose the cell the diagram
 * follows (a map's cell chosen in section 5 sets the same three). The heads are named in the
 * replaced box's tags and in its detail, not drawn as boxes.
 */
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowNode } from "../../components/processFlow/types";
import type { CheckReply, MapResult } from "./interventionsApi";
import { MAP_TITLES, positionLabels } from "./PatchMaps";
import { headByPositionTable, three } from "./sentences";
import { threeRunsFlow, type MapKind, type Site } from "./threeRunsFlow";

const KINDS: MapKind[] = ["resid", "outputs", "heads", "head_by_position"];

function axes(result: MapResult, kind: MapKind): { rows: string[]; columns: string[] } {
  const maps = result.maps;
  if (kind === "head_by_position") return { rows: headByPositionTable(maps.head_by_position, maps.resid.columns).rows, columns: positionLabels(maps.resid.columns) };
  if (kind === "heads") return { rows: maps.heads.rows, columns: maps.heads.columns };
  return { rows: maps[kind].rows, columns: positionLabels(maps[kind].columns) };
}

function SiteControls({ result, site, onSite }: { result: MapResult; site: Site; onSite: (site: Site) => void }) {
  const { rows, columns } = axes(result, site.map);
  return <fieldset className="intervene-fields">
    <legend>The cell the diagram follows</legend>
    <Explained id="interventions.follow.map">{control => <label>Map<select {...control} value={site.map}
      onChange={event => onSite({ map: event.target.value as MapKind, row: 0, col: 0 })}>
      {KINDS.map(kind => <option key={kind} value={kind}>{MAP_TITLES[kind]}</option>)}
    </select></label>}</Explained>
    <Explained id="interventions.follow.row">{control => <label>Row<select {...control} value={site.row}
      onChange={event => onSite({ ...site, row: Number(event.target.value) })}>
      {rows.map((row, index) => <option key={row} value={index}>{row}</option>)}
    </select></label>}</Explained>
    <Explained id="interventions.follow.column">{control => <label>Column<select {...control} value={site.col}
      onChange={event => onSite({ ...site, col: Number(event.target.value) })}>
      {columns.map((column, index) => <option key={column} value={index}>{column}</option>)}
    </select></label>}</Explained>
  </fieldset>;
}

export function RunsFlow({ check, result, site, onSite, source }: {
  check: CheckReply; result: MapResult | null; site: Site; onSite: (site: Site) => void; source: string;
}) {
  const flow = threeRunsFlow(check, result ? { result, site } : null, source);
  if (!flow) return <p>The three runs are drawn once a pair passes its checks.</p>;
  // The heads, which are not boxes: an attention box's detail lists what each head's patch restored.
  const detail = (node: FlowNode) => {
    if (!result || !node.id.endsWith("-attention")) return null;
    const layer = Number(/^block-(\d+)-attention$/.exec(node.id)?.[1]);
    const heads = result.maps.heads.restored[layer];
    if (!heads) return null;
    return <p>This block has {heads.length} heads. Each patched on its own at every position, they restore: {heads.map((value, head) => `head ${head} ${three(value)}`).join(", ")}. Choose one in the heads map, or with the controls below, to follow it.</p>;
  };
  return <div className="intervene-part">
    <p>Each lane is one run of the same saved step, from the <GlossaryTerm term="Embedding">embeddings</GlossaryTerm> to the scores at the last position.</p>
    <p className="intervene-summary">{flow.summary}</p>
    <div className="intervene-frame">
      <ProcessFlow label="The clean run, the corrupted run, and the corrupted run with one vector copied in" lanes={flow.lanes} across={flow.across} detail={detail} />
    </div>
    {result && <SiteControls result={result} site={site} onSite={onSite} />}
  </div>;
}
