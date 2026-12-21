/**
 * What the lesson may say it measured, read from the measurement record itself,
 * `runtime/hub_models/measurement.json` (plan task 6, reviewed by a second agent): CLIPSeg
 * run through the lab's own routes on the owner's Mac on 21 December 2026. Nothing here is
 * typed by hand: each number is worked out from the record's runs, so a new record changes
 * the page, and `measured.test.ts` fails until the sentences are checked against it.
 *
 * Every sentence the page builds from these starts with `MEASURED`, so it is never read as
 * a promise for another computer (the record's own `scope` says the same).
 */
import measurement from "../../../../runtime/hub_models/measurement.json";
import { recordedDate } from "./format";

interface RecordedRun {
  name: string;
  series?: number;
  picture: string;
  phrases: string[];
  state: string;
  seconds: number;
  peak_sampled_rss_bytes: number;
  image?: number[];
  note?: string;
}

const RECORD = "runtime/hub_models/measurement.json";
const runs = measurement.runs as RecordedRun[];
const reviewRuns = measurement.independent_review.runs as RecordedRun[];
const everyRun = [...runs, ...reviewRuns];
const finished = (run: RecordedRun) => run.state === "finished";
const theExample = (run: RecordedRun) => run.picture === "example" && run.phrases.length === 3;

/** "21 December 2026". */
export const MEASURED_DATE = recordedDate(measurement.measured_on);
/** The opening every measured sentence has. */
export const MEASURED = `Measured on the owner’s Mac on ${MEASURED_DATE}`;
export const MEASUREMENT_FILE = RECORD;

/** The Mac, as `GET /api/system` described it then. */
export const MACHINE = {
  system: measurement.machine.operating_system === "Darwin" ? "macOS" : measurement.machine.operating_system,
  cpus: measurement.machine.cpu_count,
  memoryGiB: Math.round(measurement.machine.memory_bytes / 1024 ** 3),
};

const roundedRange = (values: number[]) => ({ low: Math.round(Math.min(...values)), high: Math.round(Math.max(...values)) });

/**
 * Seconds from starting the model process to its end (the record's `seconds`) for the
 * example picture with its three phrases, after series 1: series 2 and 3 and the review's
 * runs, made while other agents' work ran on the Mac but less of it.
 */
export const EXAMPLE_SECONDS = roundedRange(everyRun
  .filter((run) => finished(run) && theExample(run) && (run.series === undefined || run.series >= 2))
  .map((run) => run.seconds));

/** The slowest finished run of series 1, when the Mac was busier (whatever its picture). */
export const BUSIER_SECONDS = Math.round(Math.max(...runs.filter((run) => finished(run) && run.series === 1).map((run) => run.seconds)));

/** The first run after the download, and whether it was the slowest of the example picture's runs. */
const firstRun = runs.find((run) => run.note === "first run after the download")!;
export const FIRST_RUN_SECONDS = Math.round(firstRun.seconds);
export const FIRST_RUN_WAS_SLOWEST_EXAMPLE = everyRun.filter((run) => finished(run) && theExample(run))
  .every((run) => run.seconds <= firstRun.seconds);

const gigabytes = (bytes: number, round: (value: number) => number) => round(bytes / 1e8) / 10;

/** The sampled peak memory of the example picture's runs with three phrases, in GB to a tenth (low rounded down, high up). */
const examplePeaks = everyRun.filter((run) => finished(run) && theExample(run)).map((run) => run.peak_sampled_rss_bytes);
export const EXAMPLE_MEMORY_GB = { low: gigabytes(Math.min(...examplePeaks), Math.floor), high: gigabytes(Math.max(...examplePeaks), Math.ceil) };

/** The highest sampled peak of any run, and its picture's size and phrase count. */
const highest = everyRun.reduce((top, run) => run.peak_sampled_rss_bytes > top.peak_sampled_rss_bytes ? run : top);
export const HIGHEST_PEAK = {
  gb: gigabytes(highest.peak_sampled_rss_bytes, Math.round),
  width: highest.image?.[0] ?? 0,
  height: highest.image?.[1] ?? 0,
  phrases: highest.phrases.length,
};

/** What `model.safetensors` holds, from its header. */
export const WEIGHTS = {
  floatTensors: measurement.weights.number_types.F32.tensors,
  floatValues: measurement.weights.number_types.F32.values,
  intTensors: measurement.weights.number_types.I64.tensors,
  intValues: measurement.weights.number_types.I64.values,
};

/** The classes transformers built from CLIPSeg's files. */
export const CLASSES = measurement.classes;

/** Whether the Reproduce commands printed the lab's own table, value for value. */
export const REPRODUCED = measurement.reproduce.exit_code === 0 && measurement.reproduce.table_equal_to_the_labs;

const count = (value: number) => value.toLocaleString("en-GB");
const words = ["no", "one", "two", "three", "four"];

/** Step 3's expectations before Run. */
export function runExpectations(): string {
  return `${MEASURED} (${MACHINE.system}, ${MACHINE.cpus} CPUs, ${MACHINE.memoryGiB} GiB of memory), through this step: the example picture `
    + `with its three phrases took about ${EXAMPLE_SECONDS.low} to ${EXAMPLE_SECONDS.high} seconds from starting the model process to its end `
    + `while other work ran on the Mac, and runs took up to ${BUSIER_SECONDS} seconds when the Mac was busier; the first run after the download `
    + `took ${FIRST_RUN_SECONDS} seconds. The model process’s sampled peak memory was ${EXAMPLE_MEMORY_GB.low} to ${EXAMPLE_MEMORY_GB.high} GB for the `
    + `example picture, and at most ${HIGHEST_PEAK.gb} GB, for a ${count(HIGHEST_PEAK.width)} × ${count(HIGHEST_PEAK.height)} picture with `
    + `${words[HIGHEST_PEAK.phrases] ?? HIGHEST_PEAK.phrases} phrases. These are one Mac’s numbers, not a promise for another computer.`;
}

/** The card step's note on what the weights file holds. */
export function weightsNote(): string {
  return `${MEASURED}, from the file’s header: ${count(WEIGHTS.floatValues)} numbers stored as float32, in ${WEIGHTS.floatTensors} `
    + `tensors, and ${count(WEIGHTS.intValues)} stored as int64, in ${WEIGHTS.intTensors} (the text and vision position ids).`;
}

/** The code step's note on the classes the processor line builds here. */
export function classesNote(): string {
  return `${MEASURED}, with transformers ${measurement.versions.transformers}: from these files the library built a \`${CLASSES.tokenizer}\` `
    + `for the phrases and a \`${CLASSES.image_processor}\` for the picture.`;
}

/** What the deadline message adds. */
export function deadlineNote(): string {
  return `${MEASURED}, the first run after the download took ${FIRST_RUN_SECONDS} seconds${FIRST_RUN_WAS_SLOWEST_EXAMPLE ? ", the slowest of the example picture’s runs" : ""}; `
    + `later runs of the example picture took about ${EXAMPLE_SECONDS.low} to ${EXAMPLE_SECONDS.high} seconds while other work ran.`;
}
