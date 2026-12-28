/**
 * The real benches recorded on the owner's Mac (`edgeEvidence.json`, written by
 * `scripts/record_edge_evidence.py` through the lab's own routes; lab-4gh.9 phase 6). The
 * page shows them as a recorded example beside the person's own benches, labelled with
 * the machine, the date and the load average they were taken at.
 */
import evidence from "./edgeEvidence.json";
import type { Bench, OllamaReferenceReply, VocabToken } from "./edgeApi";

export interface RecordedRun {
  preset: string; run_id: string; config: Record<string, unknown>; wall_seconds: number;
  load_before: number[]; load_after: number[];
  last_evaluation: { step: number; train_loss: number | null; val_loss: number } | null;
}

export interface RecordedBenchEntry {
  device: "cpu" | "mps"; request: Record<string, unknown>; job_seconds: number;
  load_before: number[]; load_after: number[]; bench: Bench;
}

export interface EdgeEvidence {
  version: 1; about: string; recorded_on: string;
  machine: { label: string; platform: string; machine: string; cpu_count: number | null; python: string; torch: string };
  training: RecordedRun[]; benches: RecordedBenchEntry[]; vocab: Record<string, VocabToken[]>;
  ollama: null | { request: { model: string; prompt: string }; load_before: number[]; load_after: number[]; recorded_on: string; reply: OllamaReferenceReply };
}

export const recorded = evidence as unknown as EdgeEvidence;

/** The key a recorded bench has in the bench picker and the address (`?bench=`). */
export const recordedKey = (index: number) => `recorded-${index}`;

/** "28 December 2026" from "2026-12-28". */
export function longDate(iso: string): string {
  return new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
}

/** The one-minute load averages of every repetition and of the bench, before and after, as a range. */
export function loadRange(entry: RecordedBenchEntry): { low: number; high: number } {
  const values = [entry.load_before[0]!, entry.load_after[0]!];
  for (const variant of entry.bench.variants) for (const row of variant.timing?.repetitions ?? []) {
    if (row.load_before) values.push(row.load_before[0]!);
    if (row.load_after) values.push(row.load_after[0]!);
  }
  return { low: Math.min(...values), high: Math.max(...values) };
}

/** "a", "a and b", "a, b and c". */
export function inWords(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** Each recorded run's size as the record names it ("Small"), or null for a run it does not name. */
export function recordedSizes(entry: RecordedBenchEntry, evidence: EdgeEvidence = recorded): (string | null)[] {
  return entry.bench.runs.map(run => {
    const preset = evidence.training.find(row => row.run_id === run.run_id)?.preset;
    return preset ? preset[0]!.toUpperCase() + preset.slice(1) : null;
  });
}

export function recordedLabel(entry: RecordedBenchEntry, evidence: EdgeEvidence = recorded): string {
  const [first, ...others] = recordedSizes(entry, evidence).map(size => size ?? "a GPT");
  const names = others.length ? `${first} with ${inWords(others)}` : first;
  return `Recorded example: ${names} on the ${entry.device === "cpu" ? "CPU" : "MPS device"} (${evidence.machine.label}, ${longDate(evidence.recorded_on)})`;
}
