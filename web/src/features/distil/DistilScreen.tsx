/**
 * Teach a small model (/distil): the distillation lesson's screen (design:
 * docs/superpowers/specs/2026-12-28-distillation-lesson-design.md, phase 4).
 *
 * It leads with what was measured (the recorded result), then lets a person do each step on
 * this computer: check the teacher, write a synthetic set, clean it, train a student, score it
 * once on the authored test split, and keep or delete what they made. One section shows at a
 * time, named in the address (`?section=`), with the chosen set and student (`?set=`,
 * `?student=`), so a reload or a shared address opens the same place. Without a chosen set or
 * student, the one going now is opened (the page finds a running job), else the newest.
 *
 * Opening the screen contacts nothing; each section says which press sends what.
 */
import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { Link, useSearchParams } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { overviewQuery, setQuery, setsQuery, studentQuery, studentsQuery } from "./distilApi";
import { CleanSetSection } from "./CleanSet";
import { KeptSection } from "./Kept";
import { ReadItSection } from "./ReadIt";
import { RecordedSection } from "./Recorded";
import { ScoreSection, TeachSection } from "./Student";
import { TeacherCheckSection } from "./TeacherCheck";
import { TheJobSection } from "./TheJob";
import { WriteSetSection } from "./WriteSet";
import "./distil.css";

export const SECTIONS = [
  { id: "measured", label: "1. What was measured" },
  { id: "job", label: "2. The job" },
  { id: "teacher", label: "3. Check the teacher" },
  { id: "write", label: "4. Write the data" },
  { id: "clean", label: "5. Clean it" },
  { id: "teach", label: "6. Teach the student" },
  { id: "score", label: "7. Score it once" },
  { id: "kept", label: "8. Kept here" },
  { id: "read", label: "9. Read it" },
] as const;
type SectionId = (typeof SECTIONS)[number]["id"];

export function DistilScreen() {
  const [search, setSearch] = useSearchParams();
  const asked = search.get("section");
  const section: SectionId | null = asked === null ? "measured" : SECTIONS.find(entry => entry.id === asked)?.id ?? null;
  const overview = useQuery(overviewQuery);
  const sets = useQuery(setsQuery);
  const students = useQuery(studentsQuery);
  const busyStudent = overview.data?.busy.student?.id ?? null;
  const setId = search.get("set") ?? overview.data?.busy.set ?? sets.data?.find(entry => !entry.damaged)?.id ?? null;
  const studentId = search.get("student") ?? busyStudent ?? students.data?.find(entry => !entry.damaged)?.id ?? null;
  const set = useQuery({ ...setQuery(setId ?? ""), enabled: !!setId });
  const student = useQuery({ ...studentQuery(studentId ?? ""), enabled: !!studentId });

  const heading = useRef<HTMLHeadingElement>(null);
  const moved = useRef(false);
  useEffect(() => {
    // Focus the section's heading after a press of the section list (not on first opening).
    if (moved.current) heading.current?.focus();
  }, [section]);

  const link = (id: SectionId) => {
    const params = new URLSearchParams(search);
    params.set("section", id);
    return `/distil?${params}`;
  };
  const choose = (key: "set" | "student") => (id: string | null) => setSearch(previous => {
    const params = new URLSearchParams(previous);
    if (id) params.set(key, id); else params.delete(key);
    return params;
  }, { replace: true });
  const current = SECTIONS.find(entry => entry.id === section);

  return <Page title="Teach a small model"
    lede={<>A large model labels data and a small one learns from it: <GlossaryTerm term="Distillation">distillation</GlossaryTerm>, measured here on one task, with what it kept and what it lost.</>}>
    <div className="dl">
      <nav className="dl-sections" aria-label="Sections of the lesson">
        {SECTIONS.map(entry => <Link key={entry.id} className="button button--small" to={link(entry.id)} onClick={() => { moved.current = true; }}
          aria-current={section === entry.id ? "page" : undefined}>{entry.label}</Link>)}
      </nav>
      {section === null ? <p role="status">This address names no section of the lesson. <Link to="/distil">Open what was measured</Link>.</p>
        : <section className="dl-section" aria-labelledby="dl-section-heading">
          <h2 id="dl-section-heading" className="dl-heading" tabIndex={-1} ref={heading}>{current!.label.replace(/^\d+\. /, "")}</h2>
          {section === "measured" ? <RecordedSection />
            : section === "kept" ? <KeptSection setId={setId} studentId={studentId} onSet={choose("set")} onStudent={choose("student")} />
              : overview.isPending ? <Loading label="Reading the lesson" />
                : overview.isError ? <ErrorState error={overview.error} retry={() => void overview.refetch()} />
                  : <>
                    {section === "job" && <TheJobSection overview={overview.data} arm={student.data ? Object.values(student.data.arms)[0] ?? null : null} />}
                    {section === "teacher" && <TeacherCheckSection overview={overview.data} />}
                    {(section === "write" || section === "clean" || section === "teach" || section === "read") && set.isError && <ErrorState error={set.error} retry={() => void set.refetch()} />}
                    {section === "teach" && student.isError && <ErrorState error={student.error} retry={() => void student.refetch()} />}
                    {section === "write" && <WriteSetSection overview={overview.data} set={set.data ?? null} onChoose={choose("set")} />}
                    {section === "clean" && (setId && set.isPending ? <Loading label="Reading the set" /> : <CleanSetSection set={set.data ?? null} testN={overview.data.task.authored.test} />)}
                    {section === "teach" && <TeachSection overview={overview.data} set={set.data ?? null} student={student.data ?? null} onChoose={choose("student")} />}
                    {section === "read" && (setId && set.isPending ? <Loading label="Reading the set" />
                      : set.isError ? null : <ReadItSection set={set.data ?? null} />)}
                    {section === "score" && (student.isError ? <ErrorState error={student.error} retry={() => void student.refetch()} />
                      : studentId && student.isPending ? <Loading label="Reading the student" />
                        : <ScoreSection overview={overview.data} student={student.data ?? null} />)}
                  </>}
        </section>}
    </div>
  </Page>;
}
