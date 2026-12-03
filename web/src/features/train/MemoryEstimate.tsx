/** Named working arrays and saved files for the proposed training configuration. */

import { useId } from "react";
import { Link } from "react-router";
import { VisualReading } from "../../components/VisualReading";
import type { Device, DiskEstimate, MemoryEstimate as MemoryEstimateData } from "../../api/types";
import { formatBytes, formatCount } from "../../components/format";
import "./MemoryEstimate.css";

type Segment = { name: string; bytes: number; series: "weights" | "gradients" | "moments" | "cache" | "measurement" };
const DEVICE_LABEL: Record<Device, string> = { cpu: "CPU", mps: "MPS", cuda: "CUDA" };

type Inference = MemoryEstimateData["inference"];

function inferenceArrayBytes({ weight_bytes, kv_cache }: Inference): number {
  return weight_bytes + (kv_cache?.max_payload_bytes_per_sequence ?? 0);
}

export function RuntimeMemorySummary({ inference, kind, status }: {
  inference: Inference | undefined;
  kind: "gpt" | "embedding";
  status?: string;
}) {
  const titleId = useId();
  const Heading = kind === "gpt" ? "h3" : "h4";
  const cache = inference?.kv_cache;
  const bytes = inference ? inferenceArrayBytes(inference) : 0;

  return (
    <section className="memory-estimate__runtime-summary" aria-labelledby={titleId}>
      <Heading id={titleId}>Memory to run after training</Heading>
      {inference ? <>
        <p><strong className="memory-estimate__runtime-amount num">{formatBytes(bytes)}</strong> in accounted model arrays on {DEVICE_LABEL[inference.device]}.</p>
        {cache ? (
          <p>This includes FP32 weights and the nominal key-value cache for one reply at {formatCount(cache.max_context_tokens)} context tokens.</p>
        ) : kind === "embedding" ? (
          <p>This counts FP32 weights for the embedding model trained from scratch. Encoding or ranking also uses temporary arrays that depend on the input.</p>
        ) : (
          <p>This estimate covers FP32 weights only. No cache estimate is included.</p>
        )}
        <p>Temporary calculations, opening a full checkpoint and other work in the lab can use more RAM.</p>
        <details className="memory-estimate__details">
          <summary>What this estimate includes</summary>
          {cache ? <>
            <p>The weights and nominal cache add up to <strong className="num">{formatCount(inference.weight_bytes)} + {formatCount(cache.max_payload_bytes_per_sequence)} = {formatCount(bytes)} bytes</strong>.</p>
            <p>The fixed weights use four bytes per number. The cache grows with each retained token and each active reply keeps its own cache.</p>
          </> : (
            <p>The FP32 weights contain {formatCount(inference.weight_bytes / 4)} numbers at four bytes each, for {formatCount(inference.weight_bytes)} bytes.</p>
          )}
          {kind === "gpt" ? (
            <p><Link to="/guides/follow-a-chat-decision#measure-a-native-reply">Measure a native reply in Chat</Link> to sample RAM used by the whole lab server during a real reply. Short peaks can fall between samples.</p>
          ) : (
            <p>Observe memory while encoding representative questions or passages to see how much working space that run uses.</p>
          )}
        </details>
      </> : (
        <p role="status">{status}</p>
      )}
    </section>
  );
}

function MemoryStack({ segments, scale }: { segments: Segment[]; scale: number }) {
  const total = segments.reduce((sum, segment) => sum + segment.bytes, 0);
  return (
    <>
      <div className="memory-estimate__track" aria-hidden="true">
        <div className="memory-estimate__stack" style={{ inlineSize: `${100 * total / scale}%` }}>
          {segments.map(({ series, bytes }) => (
            <span key={series} className={`memory-estimate__segment memory-estimate__segment--${series}`} style={{ flexGrow: bytes }} />
          ))}
        </div>
      </div>
      <dl className="memory-estimate__legend">
        {segments.map(({ name, bytes, series }) => (
          <div key={series}>
            <dt><span aria-hidden="true" className={`memory-estimate__swatch memory-estimate__segment--${series}`} />{name}</dt>
            <dd>{formatBytes(bytes)}</dd>
          </div>
        ))}
      </dl>
    </>
  );
}

export function DiskEstimateLine({ disk, kind }: { disk: DiskEstimate; kind: "gpt" | "embedding" }) {
  if (kind === "embedding") {
    return (
      <p className="estimate__line" data-testid="estimate-disk">
        Estimated <strong>{formatBytes(disk.total_bytes)}</strong> for {formatCount(disk.checkpoints)} full checkpoints, including update 0.
      </p>
    );
  }
  const checkpoints = `${formatCount(disk.checkpoints)} ${disk.checkpoints === 1 ? "checkpoint" : "checkpoints"}, ${formatBytes(disk.checkpoint_bytes)}`;
  const snapshots = disk.snapshots > 0
    ? `${formatCount(disk.snapshots)} ${disk.snapshots === 1 ? "snapshot" : "snapshots"}, ${formatBytes(disk.snapshot_bytes)}`
    : "no snapshots";
  return (
    <p className="estimate__line" data-testid="estimate-disk">
      On disk, {checkpoints} and {snapshots}. <strong>{formatBytes(disk.total_bytes)}</strong> for those model files.
    </p>
  );
}

export function MemoryEstimate({ memory, disk, kind }: {
  memory: MemoryEstimateData;
  disk: DiskEstimate | null;
  kind: "gpt" | "embedding";
}) {
  const { weights, training, inference } = memory;
  const measurement = training.weight_update_measurement;
  const cache = inference.kv_cache;
  const trainingSegments: Segment[] = [
    { name: "Weights (FP32)", bytes: weights.bytes, series: "weights" },
    { name: "Gradients", bytes: training.gradient_bytes, series: "gradients" },
    { name: "AdamW moments", bytes: training.adamw_moment_bytes, series: "moments" },
  ];
  const runtimeSegments: Segment[] = [{ name: "Weights (FP32)", bytes: inference.weight_bytes, series: "weights" }];
  let trainingSubtotal = training.core_tensor_bytes;
  if (measurement) {
    const bytes = measurement.before_copy_bytes + measurement.scratch_bytes;
    trainingSegments.push({ name: "Weight update measurement", bytes, series: "measurement" });
    trainingSubtotal += bytes;
  }
  if (cache) runtimeSegments.push({ name: "Key-value cache", bytes: cache.max_payload_bytes_per_sequence, series: "cache" });
  // Compare both working-memory bars on the same scale. The saved files have their own total.
  const scale = Math.max(trainingSubtotal, inferenceArrayBytes(inference), 1);

  return (
    <section className="memory-estimate" aria-label="Memory and saved files">
      <h3>Memory and saved files</h3>
      {kind === "embedding" && <RuntimeMemorySummary inference={inference} kind={kind} />}
      <VisualReading
        what="Estimated space for the model’s numerical arrays while learning and while using it. These bars describe working memory, not the files saved on disk."
        how="Both bars use the same byte scale. Each colour is a named group of arrays; longer segments need more memory. The legend gives the actual accounted byte amounts."
        why="Training needs weights, their gradients and AdamW’s running averages. Inference uses the learned weights without those training arrays, but still needs temporary working space."
        notice={`Weights alone contain ${formatCount(weights.bytes / 4)} FP32 numbers × 4 bytes = ${formatCount(weights.bytes)} bytes. The accounted training subtotal is ${formatBytes(trainingSubtotal)}.`}
        source="Calculated from the proposed architecture and settings, with shared weights counted once. The cache estimate, when present, assumes one sequence at full context."
        limits="These are selected array payloads, not a measured peak or a guarantee the run fits. Temporary activations, allocator overhead, other processes and concurrent requests can require more. Disk storage preserves a model; it does not replace the working arrays used by this trainer."
      />
      <div className="memory-estimate__stage">
        <h4>Training on {DEVICE_LABEL[training.device]}</h4>
        <MemoryStack segments={trainingSegments} scale={scale} />
        <p>Accounted subtotal <strong className="num">{formatBytes(trainingSubtotal)}</strong></p>
        {measurement && <p>The weight measurement holds {formatCount(measurement.before_copy_bytes)} bytes of starting values
          and uses {formatCount(measurement.scratch_bytes)} bytes of working arrays. Allocator overhead is separate.</p>}
        {training.batch_ids_bytes !== null && (
          <p>Input and target IDs in one batch <span className="num">{formatBytes(training.batch_ids_bytes)}</span></p>
        )}
        <p>Activations and working space add to this subtotal.</p>
        {training.device === "mps" && <p>On Apple silicon, MPS and the CPU draw from the same system memory.</p>}
        {training.notes.includes("rollback_working_copies_excluded") && (
          <p>The encoder also keeps copies of weights and optimiser state so it can undo a failed update.</p>
        )}
      </div>
      <div className="memory-estimate__stage">
        <h4>Runtime on {DEVICE_LABEL[inference.device]}</h4>
        <MemoryStack segments={runtimeSegments} scale={scale} />
        {cache ? (
          <p>The cache bar shows the nominal array payload for one sequence at full context ({formatCount(cache.max_context_tokens)} tokens). Each token adds <span className="num">{formatBytes(cache.bytes_per_context_token)}</span> of keys and values.</p>
        ) : kind === "gpt" ? (
          <p>No key-value cache payload is included in this estimate. When the model runs without a cache, it recomputes the whole context for each prediction.</p>
        ) : (
          <p>Encoding passages and questions also uses memory for temporary results and ranking.</p>
        )}
      </div>
      <div className="memory-estimate__stage memory-estimate__stage--disk">
        <h4>Saved model files</h4>
        {disk ? <>
          <DiskEstimateLine disk={disk} kind={kind} />
          <p>A full checkpoint also keeps optimiser state and other information needed to resume training.</p>
          {kind === "gpt" && <p>A snapshot keeps weights and metadata for using or inspecting the model.</p>}
        </> : <p>Saved file sizes are unavailable for these settings.</p>}
      </div>
      <details className="memory-estimate__details">
        <summary>Why working memory is needed</summary>
        <p>The processor reads the weights and builds temporary results called activations. During training it uses those results to calculate gradients, which describe how changing the weights affects loss.</p>
        <p>A shared weight counts once. At four bytes per FP32 parameter, the exact weight payload is <span className="num">{formatCount(weights.bytes / 4)} × 4 = {formatCount(weights.bytes)} bytes</span>.</p>
        <p>AdamW keeps two running averages per learned number after the first update. The subtotal leaves out step counters, temporary arrays in PyTorch, the training data reader and other work the lab is doing.</p>
        {kind === "gpt" ? (
          <>
            <p>Chat and Explore currently open the saved model on the CPU. Opening a checkpoint, computing a reply and serving concurrent requests use additional memory.</p>
            {cache && <p>The cache reuses one key and one value for each retained position in each layer. Those arrays can share a larger block of memory. The cache estimate excludes that extra storage and temporary arrays. Once the sequence outgrows the context, the lab recomputes the whole latest window for each new token.</p>}
          </>
        ) : (
          <p>Opening an encoder checkpoint also reads and checks the saved training state. Encoding and ranking use temporary arrays whose sizes depend on the inputs.</p>
        )}
        <p>Saved files preserve results for later. The live calculation uses working memory. These figures describe selected arrays and saved files for the proposed run. Peak memory has to be measured while the lab is running.</p>
      </details>
    </section>
  );
}
