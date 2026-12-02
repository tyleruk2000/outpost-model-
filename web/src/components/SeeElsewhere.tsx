/** Links to other tools. All descriptions are bundled locally. */
import { useId } from "react";
import { resources, type ResourceLink, type ResourceTopic } from "../features/resources/catalogue";
import "./SeeElsewhere.css";

export function ResourceList({ entries, compact = false }: { entries: ResourceLink[]; compact?: boolean }) {
  const noticeId = useId();
  return (
    <>
      <span id={noticeId} className="visually-hidden">Opens in a new tab outside the lab.</span>
      <ul className="elsewhere__list">
        {entries.map((entry) => (
          <li key={entry.href} className="elsewhere__item">
            <a className="elsewhere__link" href={entry.href} target="_blank" rel="noreferrer" aria-describedby={noticeId}>
              {entry.title}
            </a>{" "}
            {entry.checked === null ? <span className="elsewhere__checked">not checked</span> : (
              <>
                <span className="elsewhere__what">{compact ? entry.look : entry.what}</span>{" "}
                {!compact && <details>
                  <summary>What to try<span className="visually-hidden"> in {entry.title}</span></summary>
                  <p>{entry.look}</p>
                  <p>{entry.when}</p>
                  {entry.evidence && <p><strong>Evidence:</strong> {entry.evidence}</p>}
                  {entry.lab && <p><a href={entry.lab.href}>Try in Model lab: {entry.lab.title}</a></p>}
                </details>}
                <span className="elsewhere__checked">Checked <time dateTime={entry.checked}>{entry.checked}</time>.</span>
              </>
            )}
          </li>
        ))}
      </ul>
    </>
  );
}

export function SeeElsewhere({ topic }: { topic: ResourceTopic }) {
  const entries = resources.filter((resource) => resource.topics.includes(topic));
  if (entries.length === 0) return null;
  return (
    <aside className="elsewhere" aria-label="See elsewhere">
      <p className="elsewhere__heading">See elsewhere</p>
      <ResourceList entries={entries} compact />
    </aside>
  );
}
