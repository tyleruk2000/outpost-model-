/**
 * Section 5: speed and memory by variant, one row each, worked out from the raw rows of
 * `bench.json` (`edgeMath.speed`). A variant that was not made or not timed says why.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { formatBytes, formatCount } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import type { Bench } from "./edgeApi";
import { msSpread, speed } from "./edgeMath";

export function VariantSpeed({ bench }: { bench: Bench }) {
  const mps = bench.settings.device === "mps";
  return <section className="edge-section" aria-labelledby="edge-speed-heading">
    <h2 id="edge-speed-heading">Speed and memory by variant</h2>
    <p>Each <GlossaryTerm term="Variant">variant</GlossaryTerm> is the same trained model in another number format. The 8-bit and 4-bit storage variants are <GlossaryTerm term="Storage-only quantisation">storage-only</GlossaryTerm>: their codes are turned back into 32-bit numbers before the model runs, so they save file space and then compute as the 32-bit model does. Fewer bits are not always faster: read each row rather than assume it. Peak memory is the process’s <GlossaryTerm term="Resident memory">resident memory</GlossaryTerm> at its highest; “the model added” is what building it added after the file’s bytes had arrived.{mps && " On MPS, PyTorch’s own figures for the device are shown too; on a Mac its memory is shared with the processor, so adding them to resident memory may count some bytes twice."}</p>
    <TableScroll label="Speed and memory by variant, table">
      <table className="data-table teaching-table">
        <caption>Speed and memory by variant: medians and ranges over every repetition</caption>
        <thead><tr>
          <th scope="col">Variant</th><th scope="col">File (measured)</th><th scope="col">Numbers (worked out)</th>
          <th scope="col">First token, warm</th><th scope="col">Later tokens a second, warm</th>
          <th scope="col">From a new process to the first token</th><th scope="col">Loaded process (a sum of two measurements)</th>
          <th scope="col">Peak resident memory</th><th scope="col">The model added</th>
          {mps && <th scope="col">MPS memory after building</th>}
        </tr></thead>
        <tbody>{bench.variants.map(variant => {
          if (!variant.available) return <tr key={variant.id}><th scope="row">{variant.label}</th><td colSpan={mps ? 9 : 8}>Not made: {variant.reason}</td></tr>;
          const row = speed(variant);
          const file = <><td className="edge-figure">{variant.file_bytes === undefined ? "—" : `${formatCount(variant.file_bytes)} bytes`}</td>
            <td className="edge-figure">{variant.worked_out_bytes === null ? "Measured only" : `${formatCount(variant.worked_out_bytes)} bytes`}</td></>;
          if (variant.timing?.unavailable || !row.warmFirstToken) return <tr key={variant.id}><th scope="row">{variant.label}</th>{file}<td colSpan={mps ? 7 : 6}>{variant.timing?.unavailable ?? "Not timed."}</td></tr>;
          const memory = variant.timing?.repetitions?.at(-1)?.memory.mps;
          return <tr key={variant.id}>
            <th scope="row">{variant.label}</th>{file}
            <td className="edge-figure">{msSpread(row.warmFirstToken)}</td>
            <td className="edge-figure">{row.laterTokensPerSecond ? msSpread(row.laterTokensPerSecond, "tokens a second") : "—"}</td>
            <td className="edge-figure">{row.fromNothing ? msSpread(row.fromNothing) : "—"}</td>
            <td className="edge-figure">{row.loadedProcess ? msSpread(row.loadedProcess) : "—"}</td>
            <td className="edge-figure">{row.peakResident ? formatBytes(row.peakResident.median) : "—"}</td>
            <td className="edge-figure">{row.modelAdded ? formatBytes(row.modelAdded.median) : "Not read"}</td>
            {mps && <td className="edge-figure">{memory ? Object.entries(memory).map(([key, value]) => `${key.replaceAll("_", " ")}: ${value === null ? "not read" : formatBytes(value)}`).join("; ") : "—"}</td>}
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    {bench.variants.filter(variant => variant.deprecated && variant.note).map(variant =>
      <p key={variant.id} className="edge-caption">{variant.label}: PyTorch {bench.conditions.torch}’s own warning when this bench made it, word for word: “{variant.note}”</p>)}
    <p className="edge-caption">From a new process to the first token adds, per repetition: the file read, the new process, the bytes received, building the model and its first token. Medians of memory over the repetitions. Measured with {bench.settings.threads} {bench.settings.threads === 1 ? "thread" : "threads"}; the machine’s <GlossaryTerm term="Load average">load average</GlossaryTerm> was {bench.conditions.load_before?.[0] ?? "not read"} before the bench and {bench.conditions.load_after?.[0] ?? "not read"} after{bench.conditions.cpu_count === null ? "" : `, on ${formatCount(bench.conditions.cpu_count)} cores`}.{(bench.conditions.overlap.training || bench.conditions.overlap.knowledge) && ` A ${[bench.conditions.overlap.training && "training run", bench.conditions.overlap.knowledge && "knowledge-base job"].filter(Boolean).join(" and a ")} was working at some point during the bench, so these figures may be slower than on a quiet machine.`}</p>
  </section>;
}
