/**
 * A narrow model for a search box (/narrow): the narrow-model lesson's screen (design:
 * docs/superpowers/specs/2026-12-28-narrow-model-for-outpost-design.md, phase 4).
 *
 * It leads with what was measured (the recorded read), then lets a person do each step on this
 * computer: see the job in Outpost's search box as this repository records it, what the lab had
 * measured before on narrow jobs, the examples made by code, the baselines with no training,
 * training the GPT, scoring it (on development, and the authored test once), what it costs, and
 * asking a trained run to correct a word; and, last, a prompted local chat model on the development
 * slips as a reference (phase 5), the only part that connects to anything, and only to the local
 * Ollama when its buttons are pressed. One section shows at a time, named in the address
 * (`?section=`), with the chosen run (`?run=`); without one the run going now is opened, else the
 * newest.
 *
 * Nothing else on this screen connects outside the lab.
 */
import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { Link, useSearchParams } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { BaselinesSection } from "./Baselines";
import { CostsSection } from "./Costs";
import { ExamplesSection } from "./Examples";
import { overviewQuery, runQuery, runsQuery } from "./narrowApi";
import { ReadItSection } from "./ReadIt";
import { RecordedSection } from "./Recorded";
import { ReferenceSection } from "./Reference";
import { ScoreSection } from "./Score";
import { BeforeSection, TheJobSection } from "./TheJob";
import { TrainSection } from "./Train";
import "./narrow.css";

export const SECTIONS = [
  { id: "measured", label: "1. What was measured" },
  { id: "job", label: "2. The job" },
  { id: "before", label: "3. Measured before" },
  { id: "examples", label: "4. The examples" },
  { id: "baselines", label: "5. The baselines" },
  { id: "train", label: "6. Train the GPT" },
  { id: "score", label: "7. Score it once" },
  { id: "costs", label: "8. What it costs" },
  { id: "read", label: "9. Read it" },
  { id: "reference", label: "10. A local chat model" },
] as const;
type SectionId = (typeof SECTIONS)[number]["id"];
const NEEDS_OVERVIEW: SectionId[] = ["examples", "baselines", "train", "score", "costs", "read"];

export function NarrowScreen() {
  const [search, setSearch] = useSearchParams();
  const asked = search.get("section");
  const section: SectionId | null = asked === null ? "measured" : SECTIONS.find(entry => entry.id === asked)?.id ?? null;
  const overview = useQuery({ ...overviewQuery, enabled: section !== null && NEEDS_OVERVIEW.includes(section) });
  const runs = useQuery({ ...runsQuery, enabled: section === "train" || section === "score" || section === "costs" || section === "read" });
  const runId = search.get("run") ?? overview.data?.busy?.id ?? runs.data?.find(entry => !entry.damaged)?.id ?? null;
  const run = useQuery({ ...runQuery(runId ?? ""), enabled: !!runId && (section === "train" || section === "score" || section === "costs" || section === "read") });

  const heading = useRef<HTMLHeadingElement>(null);
  const moved = useRef(false);
  useEffect(() => {
    // Focus the section's heading after a press of the section list (not on first opening).
    if (moved.current) heading.current?.focus();
  }, [section]);

  const link = (id: SectionId) => {
    const params = new URLSearchParams(search);
    params.set("section", id);
    return `/narrow?${params}`;
  };
  const chooseRun = (id: string | null) => setSearch(previous => {
    const params = new URLSearchParams(previous);
    if (id) params.set("run", id); else params.delete("run");
    return params;
  }, { replace: true });
  const current = SECTIONS.find(entry => entry.id === section);
  const runPart = () => runId && run.isPending ? <Loading label="Reading the run" />
    : run.isError ? <ErrorState error={run.error} retry={() => void run.refetch()} /> : null;

  return <Page title="A narrow model for a search box"
    lede={<>One job with one checkable answer, correcting a typed word, done by a rule, a counted model and a small GPT, and measured: a <GlossaryTerm term="Narrow model">narrow model</GlossaryTerm>, tried for Outpost’s search box in the lab only.</>}>
    <div className="nm">
      <nav className="nm-sections" aria-label="Sections of the lesson">
        {SECTIONS.map(entry => <Link key={entry.id} className="button button--small" to={link(entry.id)} onClick={() => { moved.current = true; }}
          aria-current={section === entry.id ? "page" : undefined}>{entry.label}</Link>)}
      </nav>
      {section === null ? <p role="status">This address names no section of the lesson. <Link to="/narrow">Open what was measured</Link>.</p>
        : <section className="nm-section" aria-labelledby="nm-section-heading">
          <h2 id="nm-section-heading" className="nm-heading" tabIndex={-1} ref={heading}>{current!.label.replace(/^\d+\. /, "")}</h2>
          {section === "measured" ? <RecordedSection />
            : section === "job" ? <TheJobSection />
              : section === "before" ? <BeforeSection />
                : section === "reference" ? <ReferenceSection />
                : overview.isPending ? <Loading label="Reading the lesson" />
                  : overview.isError ? <ErrorState error={overview.error} retry={() => void overview.refetch()} />
                    : <>
                      {section === "examples" && <ExamplesSection overview={overview.data} />}
                      {section === "baselines" && <BaselinesSection overview={overview.data} />}
                      {(section === "train" || section === "score" || section === "costs" || section === "read") && runs.isError
                        && <ErrorState error={runs.error} retry={() => void runs.refetch()} />}
                      {section === "train" && <TrainSection overview={overview.data} runs={runs.data ?? []} run={run.data ?? null} runSlot={runPart()} onChoose={chooseRun} />}
                      {section === "score" && (runPart() ?? <ScoreSection overview={overview.data} run={run.data ?? null} />)}
                      {section === "costs" && (runPart() ?? <CostsSection run={run.data ?? null} />)}
                      {section === "read" && (runPart() ?? <ReadItSection overview={overview.data} run={run.data ?? null} />)}
                    </>}
        </section>}
    </div>
  </Page>;
}
