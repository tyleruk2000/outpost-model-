import { formatCount } from "../../components/format";
import type { MiniLMPrepared } from "./minilmApi";

const reasons: Record<string, string> = {
  omitted_utf16: "Text beyond the encoder limit", overlength: "More than 254 content pieces", empty_content: "No content pieces",
  unusable_positive: "A known useful passage was excluded", no_usable_negative: "No usable unrelated passage",
};

export function MiniLMPreparation({ prepared }: { prepared: MiniLMPrepared }) {
  const { counts, exclusions } = prepared;
  return <div className="corpus-inset corpus-stack" role="status">
    <p><strong>{formatCount(counts.retained_training_queries)} of {formatCount(counts.eligible_training_queries)} eligible questions retained</strong>.
      {" "}{formatCount(counts.retained_training_passages)} training passages retained. Validation questions stay in evaluation.</p>
    {Object.entries(exclusions).map(([group, entries]) => Object.keys(entries).length > 0 && <ul className="corpus-list" key={group}>
      {Object.entries(entries).map(([reason, count]) => <li key={reason}>{group.replace("_", " ")} · {reasons[reason] ?? reason} · {formatCount(count)}</li>)}
    </ul>)}
  </div>;
}
