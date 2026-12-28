/**
 * Section 8: kept here. The sets and students on this computer (`GET /api/distil/sets` and
 * `/students`), each chosen into the sections above by its address, each deleted through the
 * lab's deletion preview (kinds `distil-set` and `distil-student`). A damaged record is listed
 * with the server's words and can still be deleted.
 */
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { distilKey, type SetListed, setsQuery, type StudentListed, studentsQuery } from "./distilApi";
import { planWords, SET_STATE_WORDS, STUDENT_STATE_WORDS } from "./distilWords";
import { RecordError, when } from "./parts";

export function KeptSection({ setId, studentId, onSet, onStudent }: { setId: string | null; studentId: string | null; onSet: (id: string | null) => void; onStudent: (id: string | null) => void }) {
  const sets = useQuery(setsQuery);
  const students = useQuery(studentsQuery);
  const client = useQueryClient();
  const refresh = () => void client.invalidateQueries({ queryKey: distilKey });
  return <div className="dl-stack">
    <p>Sets and students are kept on this computer until you delete them. A count of reads of the test split stays when a student is deleted.</p>
    <div className="dl-part">
      <h3>Synthetic sets</h3>
      {sets.isPending ? <Loading label="Reading the sets" /> : sets.isError ? <ErrorState error={sets.error} retry={() => void sets.refetch()} />
        : sets.data.length === 0 ? <Empty title="No sets yet" hint="Write one in section 4." />
          : <ul className="dl-list">{sets.data.map(set => <SetItem key={set.id} set={set} chosen={set.id === setId}
            onChoose={() => onSet(set.id)} onDeleted={() => { if (set.id === setId) onSet(null); refresh(); }} />)}</ul>}
    </div>
    <div className="dl-part">
      <h3>Students</h3>
      {students.isPending ? <Loading label="Reading the students" /> : students.isError ? <ErrorState error={students.error} retry={() => void students.refetch()} />
        : students.data.length === 0 ? <Empty title="No students yet" hint="Train one in section 6." />
          : <ul className="dl-list">{students.data.map(student => <StudentItem key={student.id} student={student} chosen={student.id === studentId}
            onChoose={() => onStudent(student.id)} onDeleted={() => { if (student.id === studentId) onStudent(null); refresh(); }} />)}</ul>}
    </div>
  </div>;
}

function SetItem({ set, chosen, onChoose, onDeleted }: { set: SetListed; chosen: boolean; onChoose: () => void; onDeleted: () => void }) {
  const deletion = serverDeletion("distil-set", set.id);
  return <li className="dl-item selectable-card" aria-current={chosen ? "true" : undefined}>
    <p><strong>Set {set.id}</strong>{set.damaged ? " (damaged)" : `: ${SET_STATE_WORDS[set.state ?? ""] ?? set.state}`}</p>
    {set.damaged && set.error ? <RecordError error={set.error} /> : <p className="dl-caption">
      {set.teacher?.model ?? "teacher not recorded"}, {formatCount(set.calls ?? 0)} calls, made {when(set.created)}
      {set.counts ? `; ${formatCount(set.counts.train)} training lines, ${formatCount(set.counts.held)} held back` : ""}
      {set.students?.length ? `; ${set.students.length} ${set.students.length === 1 ? "student" : "students"} trained on it` : ""}.
    </p>}
    <div className="dl-actions">
      {!set.damaged && <Explained action="distil.kept.choose_set">
        {control => <button type="button" className="button button--small" {...control} disabled={chosen} onClick={onChoose}>{chosen ? "Chosen" : "Choose"}</button>}
      </Explained>}
      <ConfirmDeletion label="Delete" title={`Delete set ${set.id}?`} load={deletion.load} confirm={deletion.confirm} onDeleted={onDeleted} level={4}
        keeps="A dataset saved from it stays in Datasets." />
    </div>
  </li>;
}

function StudentItem({ student, chosen, onChoose, onDeleted }: { student: StudentListed; chosen: boolean; onChoose: () => void; onDeleted: () => void }) {
  const deletion = serverDeletion("distil-student", student.id);
  return <li className="dl-item selectable-card" aria-current={chosen ? "true" : undefined}>
    <p><strong>Student {student.id}</strong>{student.damaged ? " (damaged)" : `: ${STUDENT_STATE_WORDS[student.state ?? ""] ?? student.state}`}</p>
    {student.damaged && student.error ? <RecordError error={student.error} /> : <p className="dl-caption">
      {student.candidate} on set {student.set_id}, made {when(student.created)}
      {student.plan ? `; ${planWords(student.plan as { arm: "hard" | "soft"; seed: number }[])}` : ""}
      {student.evaluation === "complete" ? "; scored" : student.evaluation === "running" ? "; being scored" : student.evaluation === "failed" ? "; its last scoring failed" : "; not scored"}
      {student.test_reads ? `, ${student.test_reads} ${student.test_reads === 1 ? "read" : "reads"} of the test split` : ""}.
    </p>}
    <div className="dl-actions">
      {!student.damaged && <Explained action="distil.kept.choose_student">
        {control => <button type="button" className="button button--small" {...control} disabled={chosen} onClick={onChoose}>{chosen ? "Chosen" : "Choose"}</button>}
      </Explained>}
      <ConfirmDeletion label="Delete" title={`Delete student ${student.id}?`} load={deletion.load} confirm={deletion.confirm} onDeleted={onDeleted} level={4}
        keeps="The lab’s count of reads of the test split keeps this student’s reads." />
    </div>
  </li>;
}
