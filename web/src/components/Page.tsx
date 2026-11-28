/** The frame of every screen: its title, any actions beside it, and its content. */

import { type ReactNode, useEffect } from "react";
import "./Page.css";

export interface PageProps {
  title: string;
  /** A line under the title saying what the screen is for. */
  lede?: ReactNode;
  actions?: ReactNode;
  children?: ReactNode;
}

export function Page({ title, lede, actions, children }: PageProps) {
  useEffect(() => {
    document.title = `${title} · Model lab`;
  }, [title]);
  return (
    <div className="page">
      <header className="page__header">
        <div>
          <h1 className="page__title">{title}</h1>
          {lede ? <p className="page__lede">{lede}</p> : null}
        </div>
        {actions ? <div className="page__actions">{actions}</div> : null}
      </header>
      <div className="page__content">{children}</div>
    </div>
  );
}
