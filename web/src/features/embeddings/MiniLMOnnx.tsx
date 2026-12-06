import { useIsMutating, useMutation, useQuery } from "@tanstack/react-query";
import { Explained } from "../../components/ControlHelp";
import { useState } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import { formatBytes, formatCount } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import type { Grade } from "./api";
import { GradeLabel } from "./Grades";
import { prepareEvidencePath } from "./evidenceLinks";
import { miniLMReadingKey, type SelectedMiniLMStep } from "./minilmApi";
import { MacOnly, useNotMac } from "../../components/MacOnly";

const ROOT = "/api/embeddings/minilm/onnx";
const GUIDE = "/guides/embedding-training#check-the-exported-encoder-in-the-worker";
const ARMS = ["pytorch", "fp32", "q8", "shipped"] as const;
const LABELS = { pytorch: "Trained PyTorch", fp32: "FP32 ONNX", q8: "Dynamic q8 ONNX", shipped: "Shipping q8" };
const FLOW = [
  { visual: "save", label: "Write the calculation as a graph", detail: "The trained weights and operations fit into one FP32 ONNX file.", why: "The worker can open the graph with its own runtime." },
  { visual: "adjust", label: "Use fewer bits in the matrix weights", detail: "The q8 graph stores selected linear weights as integers with scaling values.", why: "The file can shrink, and some calculated numbers can change." },
  { visual: "layers", label: "Run the same question and passages", detail: "The unchanged worker reads the files locally and returns 384 coordinates.", why: "Identical input and worker settings make the vector differences readable." },
  { visual: "scores", label: "Read the scores and ranks", detail: "Keep the same candidate passages and grades as you compare the results.", why: "A small change in score can reorder two close passages." },
] as const;

interface Setup { configured: boolean }
interface Rank { rank: number; score: number; grade: Grade | null; margin_to_next: number | null }
interface Comparison {
  id: string; folder: string; revision: string; per_channel: boolean; passed: boolean;
  bytes: Record<Exclude<typeof ARMS[number], "pytorch">, number>;
  initializers: { word_table_bytes: number; float_bytes: number; int8_bytes: number };
  quantised_matmuls: number; diagnostic_max_abs: number; float_hidden_max_abs: number;
  q8_case_count: number; q8_failures: number; q8_min_cosine: number; q8_max_abs: number;
  tolerances: { q8_short_cosine_min: number; q8_multi_cosine_min: number };
  question: string; passage: string; question_id: string; passage_id: string; ranking_bundle_id: string;
  ranks: Record<typeof ARMS[number], Rank>; reversals: number; overlap: number;
  trace: { id: string; coordinate: number; stretches: { shape: number[]; weight: number; mean: number; unit: number }[];
    weighted_coordinate: number; norm: number; final_coordinate: number };
}

function measured(value: number) { return value.toPrecision(6); }

export function MiniLMOnnx({ run, step, selected }: { run: string; step: number; selected: SelectedMiniLMStep }) {
  const setup = useQuery({ queryKey: ["minilm-onnx-setup"], queryFn: ({ signal }) => api.get<Setup>(ROOT + "/setup", { signal }),
    refetchOnWindowFocus: false });
  const [perChannel, setPerChannel] = useState(true);
  const reading = useIsMutating({ mutationKey: miniLMReadingKey, exact: true }) > 0;
  const compare = useMutation({ mutationKey: miniLMReadingKey, retry: false,
    mutationFn: ({ choice, reuseOnly }: { choice: boolean; reuseOnly: boolean }) => api.post<Comparison>(
      ROOT + "/runs/" + encodeURIComponent(run) + "/steps/" + step + "/compare",
      { ...selected, per_channel: choice, reuse_only: reuseOnly }) });
  const notMac = useNotMac();
  return <section className="corpus-inset corpus-stack minilm-evidence" aria-label="ONNX worker comparison">
    <h4 className="corpus-heading">Check the exported encoder in the worker</h4>
    <p>Use this check before taking a trained encoder to another runtime. Compare two files made from the same save by running the unchanged Outpost worker in a private offline copy.</p>
    {setup.isPending && <Loading label="Checking local export tools" />}
    {setup.isError && <ErrorState error={setup.error} retry={() => void setup.refetch()} />}
    {notMac && <MacOnly feature="The ONNX export check" why="the export runs under macOS’s sandbox-exec, which keeps it offline." />}
    {setup.data && !setup.data.configured && !notMac && <Empty title="Local ONNX export tools required"
      hint="To make a new comparison, configure the separate pinned Python, the local Node/WASM runtime and the development fixture."
      action={<Link to={GUIDE}>Open local export setup</Link>} />}
    {setup.data && <>
      <LearningFlow label="From saved weights to a worker's rank" steps={FLOW} />
      <Explained id="embeddings.onnx.scale">{control => <label className="corpus-textfield">Quantised weight scale
        <select {...control} value={perChannel ? "channel" : "tensor"} disabled={reading} onChange={event => {
          compare.reset();
          setPerChannel(event.target.value === "channel");
        }}>
          <option value="channel">One scale per output channel</option>
          <option value="tensor">One scale per weight matrix</option>
        </select>
      </label>}</Explained>
      {setup.data.configured && <Explained action="embeddings.onnx.check">{control => <button {...control} type="button" className="button" disabled={reading || compare.isPending}
        onClick={() => compare.mutate({ choice: perChannel, reuseOnly: false })}>Check saved export in the worker</button>}</Explained>}
      <Explained action="embeddings.onnx.open">{control => <button {...control} type="button" className="button" disabled={reading || compare.isPending}
        onClick={() => compare.mutate({ choice: perChannel, reuseOnly: true })}>Open saved comparison</button>}</Explained>
    </>}
    {compare.isPending && <Loading label={compare.variables?.reuseOnly
      ? "Verifying the saved comparison"
      : "Writing both graphs and measuring the unchanged worker"} />}
    {compare.isError && <ErrorState error={compare.error} />}
    {compare.data && compare.data.revision === selected.expected_revision && compare.data.per_channel === perChannel &&
      <MeasuredComparison report={compare.data} />}
    <Link to={GUIDE}>Follow the export and verification commands</Link>
  </section>;
}

function MeasuredComparison({ report }: { report: Comparison }) {
  const trace = report.trace;
  return <div className="corpus-stack">
    <p role="status"><strong>{report.passed ? "Passed these frozen numerical checks" : "Missed one or more frozen numerical checks"}</strong></p>
    <p>{report.q8_failures} of {report.q8_case_count} q8 cases missed a limit. The smallest FP32 to q8 cosine was {measured(report.q8_min_cosine)}. The largest coordinate change was {measured(report.q8_max_abs)}.</p>
    <p>The frozen cosine floors are {report.tolerances.q8_short_cosine_min} for one stretch and {report.tolerances.q8_multi_cosine_min} for multiple stretches. Retrieval changes are measured on the fixed example below.</p>
    <TableScroll label="Measured graph and weight bytes"><table className="data-table minilm-data-table">
      <thead><tr><th scope="col">File or weights</th><th scope="col">Measured bytes</th></tr></thead>
      <tbody>{(["fp32", "q8", "shipped"] as const).map(arm => <tr key={arm}><th scope="row">{LABELS[arm]}</th><td className="data-table__num">{formatCount(report.bytes[arm])}</td></tr>)}
        <tr><th scope="row">Word embedding table still in FP32</th><td className="data-table__num">{formatCount(report.initializers.word_table_bytes)}</td></tr>
        <tr><th scope="row">Integer weights in q8 file</th><td className="data-table__num">{formatCount(report.initializers.int8_bytes)}</td></tr>
      </tbody>
    </table></TableScroll>
    <p>{report.quantised_matmuls} linear matrix operations use int8 weights. The word embedding table accounts for {formatBytes(report.initializers.word_table_bytes)} of the q8 graph.</p>
    <p>Both runtime checks used the same input IDs. The largest trained PyTorch to FP32 graph token-state difference was {measured(report.float_hidden_max_abs)}. The separate diagnostic's largest final-coordinate difference from the unchanged worker was {measured(report.diagnostic_max_abs)}.</p>
    <h5 className="corpus-heading">Read one passage's score</h5>
    <p>{report.question}</p>
    <details><summary>Read the measured passage text</summary><p className="minilm-onnx-passage">{report.passage}</p></details>
    <p>Saved grade {report.ranks.fp32.grade === null ? "unjudged" : <GradeLabel grade={report.ranks.fp32.grade} />}</p>
    <Link to={prepareEvidencePath(report.ranking_bundle_id, { question: report.question_id, passage: report.passage_id })}>Open the saved question, passage and grade</Link>
    <TableScroll label="Measured passage scores and ranks"><table className="data-table minilm-data-table">
      <thead><tr><th scope="col">Arm</th><th scope="col">Cosine</th><th scope="col">Rank</th><th scope="col">Margin to next</th></tr></thead>
      <tbody>{ARMS.map(arm => <tr key={arm}><th scope="row">{LABELS[arm]}</th><td className="data-table__num">{measured(report.ranks[arm].score)}</td>
        <td className="data-table__num">{report.ranks[arm].rank}</td><td className="data-table__num">{report.ranks[arm].margin_to_next === null ? "Last" : measured(report.ranks[arm].margin_to_next)}</td></tr>)}</tbody>
    </table></TableScroll>
    <p>{report.overlap} of the first 3 passage IDs were shared by FP32 and q8. Across the whole inventory, {report.reversals} pairs changed order.</p>
    <details><summary>Follow one coordinate in a two-stretch diagnostic</summary>
      <VisualReading what={<>Coordinate {trace.coordinate} in the measured q8 diagnostic.</>}
        how="Read the mean and unit-vector value in each block. The worker weighs each block by its content-piece count, then scales the combined list to length one."
        why="A long passage can contribute text from its later block when the worker measures similarity."
        source="Separate diagnostic with the same file hashes, tokenizer, single-thread WASM runtime, and input IDs."
        limits="Use the unchanged worker score table to check the retrieval result." />
      <ol>{trace.stretches.map((row, index) => <li key={index}>
        {row.weight} content pieces · token rows {row.shape.join(" × ")} · mean {measured(row.mean)} · unit coordinate {measured(row.unit)}
      </li>)}</ol>
      <p>Weighted coordinate {measured(trace.weighted_coordinate)} · combined norm {measured(trace.norm)} · final coordinate {measured(trace.final_coordinate)}.</p>
    </details>
    <details><summary>Read saved export and evidence identities</summary>
      <p className="minilm-revision">Candidate <code>{report.id}</code></p>
      <p className="minilm-revision">Checkpoint <code>{report.revision}</code></p>
      <p className="minilm-revision">Local graph and report folder <code>{report.folder}</code></p>
    </details>
  </div>;
}
