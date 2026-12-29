/** Named working arrays and saved files for the proposed training configuration. */

import { useId } from "react";
import { Link } from "react-router";
import { VisualReading } from "../../components/VisualReading";
import type { Device, DiskEstimate, MemoryEstimate as MemoryEstimateData, TrainingPeak } from "../../api/types";
import { formatBytes, formatCount } from "../../components/format";
import "./MemoryEstimate.css";

type Segment = { name: string; bytes: number; series: "weights" | "gradients" | "moments" | "cache" | "measurement" | "allowance" };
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

const DEVICE_PHRASE: Record<Device, string> = { cpu: "the CPU", mps: "MPS", cuda: "CUDA" };

/**
 * The estimated peak while training (`kinds/memory.py` `gpt_training_peak`, through
 * `fleet/run_limits.py` `training_peak`): the figure a machine checks a sent run against.
 * Information only: nothing here stops a run from starting.
 */
function TrainingPeakFigure({ peak }: { peak: TrainingPeak }) {
  const over = peak.total > peak.machine_memory_bytes;
  return (
    <div className="memory-estimate__peak" data-testid="estimate-training-peak">
      <p>Estimated peak while training <strong className="num">{formatBytes(peak.total)}</strong></p>
      <p>
        The most memory one training step of this run is expected to take on {DEVICE_PHRASE[peak.device]}: the
        arrays above and the batch, the activations each layer keeps for the backward pass, and the scores for
        every vocabulary token at every position, with a quarter more for what PyTorch's memory allocator
        holds, and working space{peak.mps_blocks > 0
          ? <>, and <span className="num">{formatCount(peak.mps_blocks / 2 ** 30)}</span> GiB that PyTorch's MPS allocator can reserve without filling it</>
          : null}{peak.extra_allowance ? <>, and {formatBytes(peak.extra_allowance)} set aside for the weight measurement's blocks of MPS memory</> : null}.
      </p>
      <p>It is the same estimate a machine checks a run sent from a control lab against.</p>
      {over && (
        <p className="memory-estimate__peak-over">
          That is more than the {formatBytes(peak.machine_memory_bytes)} of memory this computer has. The lab does not stop you starting it.
        </p>
      )}
      <p>
        Fitted to 15 runs and checked on 44 more, measured on one Mac, on its CPU and MPS, with PyTorch 2.15: it came
        out above the peak physical footprint of every one. Not measured on Linux, on NVIDIA cards or with other
        PyTorch versions.{peak.extra_allowance
          ? " With Measure weight updates on MPS, this estimate has not yet been checked against measured runs." : null}
      </p>
      {peak.device === "cuda" && (
        <p>
          On an NVIDIA card the run's arrays are in the card's own memory. This estimate is
          compared with this computer's system memory, not the card's.
        </p>
      )}
    </div>
  );
}

export function MemoryEstimate({ memory, disk, kind, peak }: {
  memory: MemoryEstimateData;
  disk: DiskEstimate | null;
  kind: "gpt" | "embedding";
  /** A GPT's estimated peak while training; null or absent when the server gave none. */
  peak?: TrainingPeak | null;
}) {
  const trainingTitleId = useId();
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
  const allowance = measurement?.allocator_allowance_bytes;
  if (measurement) {
    const bytes = measurement.before_copy_bytes + measurement.scratch_bytes + (measurement.host_scratch_bytes ?? 0);
    trainingSegments.push({ name: "Weight update measurement", bytes, series: "measurement" });
    trainingSubtotal += bytes;
  }
  // Not an array: blocks the MPS allocator may reserve around the measurement's arrays. Drawn, but kept out of the subtotal.
  if (allowance) trainingSegments.push({ name: "Measurement allocator allowance", bytes: allowance, series: "allowance" });
  if (cache) runtimeSegments.push({ name: "Key-value cache", bytes: cache.max_payload_bytes_per_sequence, series: "cache" });
  // Compare both working-memory bars on the same scale. The saved files have their own total.
  const scale = Math.max(trainingSubtotal + (allowance ?? 0), inferenceArrayBytes(inference), 1);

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
      <section className="memory-estimate__stage" aria-labelledby={trainingTitleId}>
        <h4 id={trainingTitleId}>Training on {DEVICE_LABEL[training.device]}</h4>
        <MemoryStack segments={trainingSegments} scale={scale} />
        <p>Accounted subtotal <strong className="num">{formatBytes(trainingSubtotal)}</strong></p>
        <p>The subtotal counts the weights, their gradients and AdamW's two running averages: each is as large as the weights, whatever the batch.</p>
        {measurement && (measurement.host_scratch_bytes === undefined
          ? <p>The weight measurement holds {formatCount(measurement.before_copy_bytes)} bytes of starting values
            and uses {formatCount(measurement.scratch_bytes)} bytes of working arrays. Allocator overhead is separate.</p>
          : <p>The weight measurement holds {formatCount(measurement.before_copy_bytes)} bytes of starting values on MPS, padded to
            whole groups of 1,024, uses {formatCount(measurement.scratch_bytes)} bytes there for the group sums, and {formatCount(measurement.host_scratch_bytes)} bytes
            on the CPU while they are added.</p>)}
        {allowance ? <p>The measurement allocator allowance of {formatCount(allowance)} bytes is memory PyTorch's MPS memory allocator may set aside
          because it reserves memory in blocks larger than the arrays put in them: an upper bound read from the allocator's code, not an array,
          so it is drawn but not in the subtotal.</p> : null}
        {training.batch_ids_bytes !== null && (
          <p>Input and target IDs in one batch <span className="num">{formatBytes(training.batch_ids_bytes)}</span></p>
        )}
        {kind === "gpt" && peak ? <TrainingPeakFigure peak={peak} /> : <>
          <p>Activations and working space add to this subtotal.</p>
          {kind === "gpt" && <p>An estimate of the peak while training is unavailable for these settings.</p>}
        </>}
        {training.device === "mps" && <p>On Apple silicon, MPS and the CPU draw from the same system memory.</p>}
        {training.notes.includes("rollback_working_copies_excluded") && (
          <p>The encoder also keeps copies of weights and optimiser state so it can undo a failed update.</p>
        )}
      </section>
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
        <p>Saved files preserve results for later. The live calculation uses working memory. These figures describe selected arrays and saved files for the proposed run{kind === "gpt" && peak ? ", and the peak while training is an estimate" : ""}. The memory a run really takes has to be measured while the lab is running.</p>
      </details>
    </section>
  );
}
