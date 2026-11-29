/**
 * "See it elsewhere": other tools and explainers on the same topic, as plain links.
 * Nothing is fetched from them (no previews, no icons); a link opens only when it is
 * clicked, in a new tab, so leaving the lab is always the person's own choice.
 */

import "./SeeElsewhere.css";

export interface ElsewhereLink {
  title: string;
  href: string;
  /** What it is and what to look at there, in a sentence. */
  what: string;
  /** When the entry was last checked against the real page (an ISO date). */
  checked: string;
}

export function SeeElsewhere({ links, heading = "See it elsewhere" }: { links: ElsewhereLink[]; heading?: string }) {
  if (links.length === 0) return null;
  return (
    <aside className="elsewhere" aria-label={heading}>
      <p className="elsewhere__heading">{heading}</p>
      <ul className="elsewhere__list">
        {links.map((link) => (
          <li key={link.href} className="elsewhere__item">
            <a className="elsewhere__link" href={link.href} target="_blank" rel="noopener noreferrer">
              {link.title}
              <span className="visually-hidden"> (opens in a new tab, outside the lab)</span>
            </a>{" "}
            <span className="elsewhere__what">{link.what}</span> <span className="elsewhere__checked">Checked {link.checked}.</span>
          </li>
        ))}
      </ul>
    </aside>
  );
}
