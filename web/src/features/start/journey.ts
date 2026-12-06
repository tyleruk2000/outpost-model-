/**
 * The first journey: six steps from nothing to chatting with a model you trained,
 * (dataset, tokeniser, first training, look at the run, explore, chat).
 *
 * The first three steps are done when the lab holds the thing they make, read from the
 * lab's own lists, so the strip is right whichever screen made it. The last three are
 * done once this browser has opened their screen. That, and whether the strip is shown,
 * is a per-viewer convenience kept in `localStorage`; when storage is blocked it lives
 * in memory for this page and the strip still works until a reload.
 */
import { useQuery } from "@tanstack/react-query";
import { useSyncExternalStore } from "react";
import { runsQuery } from "../../api/queries";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../../api/types";
import { newest } from "../../components/newest";
import { datasetIsUsable, datasetsQuery } from "../datasets/queries";
import { tokenisersQuery } from "../tokenisers/queries";

export type Visit = "run" | "explore" | "chat";

export interface JourneyState {
  /** The strip follows the learner: set when the start screen is opened. */
  active: boolean;
  /** The learner hid the strip. */
  hidden: boolean;
  visited: Partial<Record<Visit, true>>;
}

const KEY = "modellab:first-journey";
const EMPTY: JourneyState = { active: false, hidden: false, visited: {} };
let memory: JourneyState = EMPTY;
let cachedText: string | null | undefined;
const listeners = new Set<() => void>();

function read(): JourneyState {
  let text: string | null;
  try {
    text = localStorage.getItem(KEY);
  } catch {
    return memory;
  }
  if (text === cachedText) return memory;
  cachedText = text;
  try {
    const parsed = text ? JSON.parse(text) as Partial<JourneyState> : {};
    memory = {
      active: parsed.active === true,
      hidden: parsed.hidden === true,
      visited: typeof parsed.visited === "object" && parsed.visited ? parsed.visited : {},
    };
  } catch {
    memory = EMPTY;
  }
  return memory;
}

function write(next: JourneyState): void {
  memory = next;
  try {
    const text = JSON.stringify(next);
    localStorage.setItem(KEY, text);
    cachedText = text;
  } catch { /* storage blocked: kept in memory for this page */ }
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const onStorage = (event: StorageEvent) => { if (event.key === KEY) listener(); };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

export function useJourneyState(): JourneyState {
  return useSyncExternalStore(subscribe, read, () => EMPTY);
}

/** Opening the start screen turns the strip on (and shows it again if it was hidden). */
export function followJourney(): void {
  const state = read();
  if (!state.active || state.hidden) write({ ...state, active: true, hidden: false });
}

export function hideJourney(): void {
  write({ ...read(), hidden: true });
}

export function noteVisit(visit: Visit): void {
  const state = read();
  if (!state.visited[visit]) write({ ...state, visited: { ...state.visited, [visit]: true } });
}

/** Which of the journey's screens a path is, if any. */
export function visitFor(pathname: string): Visit | undefined {
  if (/^\/runs\/(?!compare$)[^/]+$/.test(pathname)) return "run";
  if (pathname === "/explore" || pathname.startsWith("/explore/")) return "explore";
  if (pathname === "/chat" || pathname.startsWith("/chat/")) return "chat";
  return undefined;
}

export interface JourneyStep {
  title: string;
  /** What the learner does, in one line. */
  what: string;
  done: boolean;
  /** Where the step is done, and the words on the link. */
  href: string;
  action: string;
}

export interface Lab {
  datasets: DatasetInfo[];
  tokenisers: TokeniserInfo[];
  runs: RunInfo[];
}

/** The six steps, worked out from what the lab holds and what this browser opened. */
export function journeySteps(lab: Lab, visited: JourneyState["visited"]): JourneyStep[] {
  const dataset = newest(lab.datasets.filter(datasetIsUsable));
  const tokenisers = lab.tokenisers.filter(item => item.status === "ready");
  const run = newest(lab.runs.filter(item => item.kind === "gpt" && (item.steps_available ?? item.checkpoints).length > 0))
    ?? newest(lab.runs.filter(item => item.kind === "gpt"));
  const runId = run ? encodeURIComponent(run.id) : "";
  return [
    { title: "Make a dataset", what: "Collect the text the model will learn from: the built-in sample, already on this computer.",
      done: !!dataset, href: "/datasets?new=sample", action: "Make a dataset from the built-in sample" },
    { title: "Make a tokeniser", what: "Cut the text into numbered pieces, called tokens, that the model reads and predicts.",
      done: tokenisers.length > 0, href: dataset ? `/tokenisers?dataset=${encodeURIComponent(dataset.id)}` : "/tokenisers",
      action: "Make a tokeniser from your dataset" },
    { title: "Train your first model", what: "Run the short training experiment: 24 updates of a tiny model, on this computer’s CPU.",
      done: !!run, href: "/train/lesson", action: "Open the short training experiment" },
    { title: "Look at the run", what: "Read its loss, the measure of how wrong its guesses were, falling as it practised.",
      done: !!visited.run, href: run ? `/runs/${runId}` : "/runs", action: "Open your run" },
    { title: "Explore inside it", what: "Open the trained model and see the chances it gives each next token.",
      done: !!visited.explore, href: run ? `/explore?run=${runId}` : "/explore", action: "Explore your model" },
    { title: "Chat with it", what: "Give it some text and read what it writes next. Expect fragments: it is tiny.",
      done: !!visited.chat, href: run ? `/chat?run=${runId}` : "/chat", action: "Chat with your model" },
  ];
}

/** The lab's lists the journey needs, read only while `enabled`. */
export function useJourneyLab(enabled: boolean) {
  const datasets = useQuery({ ...datasetsQuery, enabled });
  const tokenisers = useQuery({ ...tokenisersQuery, enabled });
  const runs = useQuery({ ...runsQuery, enabled });
  const queries = [datasets, tokenisers, runs];
  const lab: Lab | undefined = datasets.data && tokenisers.data && runs.data
    ? { datasets: datasets.data, tokenisers: tokenisers.data, runs: runs.data } : undefined;
  return {
    lab,
    pending: queries.some(query => query.isPending),
    error: queries.find(query => query.isError)?.error ?? null,
    retry: () => { for (const query of queries) if (query.isError) void query.refetch(); },
  };
}
