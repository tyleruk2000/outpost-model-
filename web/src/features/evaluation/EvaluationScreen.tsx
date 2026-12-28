/**
 * Evaluation lab (`/evaluation`, lab-asr.1): "I changed something: is it actually better, or
 * did I just get lucky?" The design is
 * `docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md`. Five steps: Cases (build
 * or open a test set), Score (plan a run and see what it costs, run it, read every reply's
 * outcome under four code scorers and each setting's pass rate with its interval), Noise
 * (one pass rate's intervals, two settings paired on the same cases, how many cases a
 * difference needs, run-to-run against case-to-case variation), Judge (a model as the scorer,
 * measured against the code scorer) and Prompts (prompts compared on the tuning cases, the
 * leak table, and the one counted look at the held-out cases).
 *
 * Opening the screen reads the lesson's own files only (`GET /api/evaluation`). Only Connect,
 * Start, Resume and the held-out check's press contact Ollama.
 */
import { useQuery } from "@tanstack/react-query";
import { Link, useLocation, useSearchParams } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { CasesTab } from "./Cases";
import { overviewQuery, setQuery } from "./evaluationApi";
import { HELD_OUT_ANCHOR } from "./HeldOutCheck";
import { JudgeTab } from "./Judge";
import { NoiseTab } from "./Noise";
import { PromptsTab } from "./Prompts";
import { ScoreTab } from "./Score";
import "./evaluation.css";

const TABS = [
  { id: "cases", path: "/evaluation/cases", label: "1. Cases" },
  { id: "score", path: "/evaluation/score", label: "2. Score" },
  { id: "noise", path: "/evaluation/noise", label: "3. Noise" },
  { id: "judge", path: "/evaluation/judge", label: "4. Judge" },
  { id: "prompts", path: "/evaluation/prompts", label: "5. Prompts" },
] as const;

type Tab = (typeof TABS)[number]["id"];

/** The step an address names, or null for an address under /evaluation that is no step. */
function tabOf(pathname: string): Tab | null {
  if (pathname === "/evaluation" || pathname === "/evaluation/") return "cases";
  return TABS.find(entry => pathname === entry.path || pathname.startsWith(`${entry.path}/`))?.id ?? null;
}

export function EvaluationScreen() {
  const { pathname } = useLocation();
  const [search, setSearch] = useSearchParams();
  const overview = useQuery(overviewQuery);
  const tab = tabOf(pathname);
  const sets = overview.data?.sets ?? [];
  const asked = search.get("set");
  const readable = sets.filter(entry => !entry.error);
  const chosen = readable.find(entry => entry.id === asked) ?? readable[0];
  const set = useQuery({ ...setQuery(chosen?.id ?? ""), enabled: !!chosen });
  const carry = (path: string) => chosen ? `${path}?set=${encodeURIComponent(chosen.id)}` : path;
  const choose = (id: string) => setSearch(previous => {
    const params = new URLSearchParams(previous);
    params.set("set", id);
    params.delete("run");
    return params;
  }, { replace: true });
  const cases = carry("/evaluation/cases");

  return <Page title="Evaluation lab"
    lede={<>Score a model on a <GlossaryTerm term="Test set">test set</GlossaryTerm> you can check, read each <GlossaryTerm term="Pass rate">pass rate</GlossaryTerm> with the range it could move in, and keep a part of the cases unseen until the end.</>}>
    <div className="ev">
      <nav className="ev-tabs" aria-label="Evaluation lab steps">
        {TABS.map(entry => <Link key={entry.path} className="button" to={carry(entry.path)}
          aria-current={tab === entry.id ? "page" : undefined}>{entry.label}</Link>)}
      </nav>
      {tab === null ? <p role="status">This address is not a step of the Evaluation lab. <Link to={cases}>Open its cases</Link>.</p>
        : overview.isPending ? <Loading label="Reading the evaluation sets and runs" />
          : overview.isError ? <ErrorState error={overview.error} retry={() => void overview.refetch()} />
            : <>
              {asked && chosen && asked !== chosen.id && <p role="status">The address named set {asked}, which this lab does not keep, so {chosen.name ?? chosen.id} is open instead.</p>}
              {tab === "cases" && <CasesTab overview={overview.data} chosen={chosen} set={set} onChoose={choose} next={carry("/evaluation/score")} />}
              {tab === "score" && <ScoreTab overview={overview.data} chosen={chosen} set={set} cases={cases} next={carry("/evaluation/noise")} heldOut={`${carry("/evaluation/prompts")}#${HELD_OUT_ANCHOR}`} />}
              {tab === "noise" && <NoiseTab chosen={chosen} set={set} cases={cases} next={carry("/evaluation/judge")} />}
              {tab === "judge" && <JudgeTab overview={overview.data} chosen={chosen} set={set} cases={cases} next={carry("/evaluation/prompts")} />}
              {tab === "prompts" && <PromptsTab overview={overview.data} chosen={chosen} set={set} cases={cases} />}
            </>}
    </div>
  </Page>;
}
