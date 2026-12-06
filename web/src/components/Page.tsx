/** The frame of every screen: its title, any actions beside it, and its content. */

import { type ReactNode, useEffect, useLayoutEffect, useRef } from "react";
import "./Page.css";
import { LearningGuide } from "./LearningGuide";
import type { LearningTopic } from "../content/learning";

export interface PageProps {
  title: string;
  /** A line under the title saying what the screen is for. */
  lede?: ReactNode;
  actions?: ReactNode;
  children?: ReactNode;
  guide?: LearningTopic;
  /** Move keyboard focus to the title before the browser paints, for a screen opened by a
   * button on the screen before it, whose button is gone (focus would fall to the page body). */
  focusTitle?: boolean;
}

export function Page({ title, lede, actions, children, guide, focusTitle = false }: PageProps) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    document.title = `${title} · Model lab`;
  }, [title]);
  useLayoutEffect(() => {
    if (focusTitle) heading.current?.focus();
  }, [focusTitle]);
  return (
    <div className="page">
      <header className="page__header">
        <div>
          <h1 className="page__title" ref={heading} tabIndex={focusTitle ? -1 : undefined}>{title}</h1>
          {lede ? <p className="page__lede">{lede}</p> : null}
        </div>
        {actions ? <div className="page__actions">{actions}</div> : null}
      </header>
      <div className="page__content">{guide && <LearningGuide topic={guide} />}{children}</div>
    </div>
  );
}
