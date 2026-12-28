/**
 * Evaluation lab (`/evaluation`, lab-asr.1 phase 4): "I changed something: is it actually
 * better, or did I just get lucky?" The design is
 * `docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md`. This phase builds the
 * shell, the Cases tab (build or open a test set) and the Score tab (plan a run and see what
 * it costs, run it, read every reply's outcome under four code scorers, each setting's pass
 * rate with its interval, and the one counted look at the held-out cases). The Noise, Judge
 * and Prompts tabs are the next phase.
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
import { ScoreTab } from "./Score";
import "./evaluation.css";

const TABS = [
  { path: "/evaluation/cases", label: "1. Cases" },
  { path: "/evaluation/score", label: "2. Score" },
] as const;

export function EvaluationScreen() {
  const { pathname } = useLocation();
  const [search, setSearch] = useSearchParams();
  const overview = useQuery(overviewQuery);
  const tab = pathname.startsWith("/evaluation/score") ? "score" : pathname === "/evaluation" || pathname.startsWith("/evaluation/cases") ? "cases" : null;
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

  return <Page title="Evaluation lab"
    lede={<>Score a model on a <GlossaryTerm term="Test set">test set</GlossaryTerm> you can check, read each <GlossaryTerm term="Pass rate">pass rate</GlossaryTerm> with the range it could move in, and keep a part of the cases unseen until the end.</>}>
    <div className="ev">
      <nav className="ev-tabs" aria-label="Evaluation lab steps">
        {TABS.map(entry => <Link key={entry.path} className="button" to={carry(entry.path)}
          aria-current={(entry.path === "/evaluation/cases" ? tab === "cases" : tab === "score") ? "page" : undefined}>{entry.label}</Link>)}
      </nav>
      {tab === null ? <p role="status">This address is not a step of the Evaluation lab. <Link to={carry("/evaluation/cases")}>Open its cases</Link>.</p>
        : overview.isPending ? <Loading label="Reading the evaluation sets and runs" />
          : overview.isError ? <ErrorState error={overview.error} retry={() => void overview.refetch()} />
            : <>
              {asked && chosen && asked !== chosen.id && <p role="status">The address named set {asked}, which this lab does not keep, so {chosen.name ?? chosen.id} is open instead.</p>}
              {tab === "cases"
                ? <CasesTab overview={overview.data} chosen={chosen} set={set} onChoose={choose} next={carry("/evaluation/score")} />
                : <ScoreTab overview={overview.data} chosen={chosen} set={set} cases={carry("/evaluation/cases")} />}
            </>}
    </div>
  </Page>;
}
