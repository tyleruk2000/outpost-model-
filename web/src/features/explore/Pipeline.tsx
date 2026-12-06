/**
 * The model's stages in a row, from the text to the probabilities and the pick that
 * sends generation round again. The stage the panel in view shows is marked; choosing a
 * stage goes to its panel. `ChosenToken` is the chosen token, with buttons to step to its
 * neighbours, which the panel index keeps in view from anywhere on the page.
 */

import type { ArchInfo, Token } from "../../api/types";
import { exactText } from "../../components/TokenStrip";
import type { Section } from "./state";
import { partNumber, positionRange } from "../../components/partNumbers";

type Stage = "text" | "tokens" | "embeddings" | "blocks" | "unembed" | "probabilities" | "pick";

/** Which stages each panel shows. */
const SHOWN: Record<Section, Stage[]> = {
  tokens: ["text", "tokens"],
  embeddings: ["embeddings"],
  attention: ["blocks"],
  layers: ["blocks", "unembed"],
  neurons: ["blocks"],
  odds: ["probabilities"],
  attribution: ["blocks", "unembed"],
  surprise: ["probabilities"],
  walkthrough: ["embeddings", "blocks", "unembed", "probabilities"],
  step: ["pick"],
  compare: [],
};

/** The panel a stage leads to. */
const PANEL: Record<Stage, Section> = {
  text: "tokens",
  tokens: "tokens",
  embeddings: "embeddings",
  blocks: "attention",
  unembed: "layers",
  probabilities: "odds",
  pick: "step",
};

/** Where a stage leads when its own panel is not shown (a kind without attention still has layers). */
const FALLBACK: Partial<Record<Stage, Section>> = { blocks: "layers" };

export interface PipelineProps {
  arch: ArchInfo;
  /** The panels on the screen. */
  panels: Section[];
  current: Section | null;
  onGo: (section: Section) => void;
}

export function Pipeline({ arch, panels, current, onGo }: PipelineProps) {
  const lit = new Set(current ? SHOWN[current] : []);
  const target = (stage: Stage): Section | null => {
    const own = PANEL[stage];
    if (panels.includes(own)) return own;
    const other = FALLBACK[stage];
    return other && panels.includes(other) ? other : null;
  };
  const label = (stage: Stage): string => {
    switch (stage) {
      case "text":
        return "Text";
      case "tokens":
        return "Tokens";
      case "embeddings":
        return "Embeddings";
      case "blocks":
        return arch.n_layer === 1 ? `Block ${partNumber(0)}` : `Blocks ${positionRange(arch.n_layer)}`;
      case "unembed":
        return "Final norm and unembed";
      case "probabilities":
        return "Probabilities";
      case "pick":
        return "Pick and repeat";
    }
  };
  const stages: Stage[] = ["text", "tokens", "embeddings", "blocks", "unembed", "probabilities", "pick"];

  return (
    <div className="pipeline">
      <nav className="pipeline__nav" aria-label="Stages of the model">
        <ol className="pipeline__stages">
          {stages.map((stage, index) => {
            const section = target(stage);
            const here = lit.has(stage);
            const className = `pipeline__stage${here ? " pipeline__stage--here" : ""}`;
            const content =
              stage === "blocks" ? (
                <>
                  <span>{label(stage)}</span>
                  <span className="pipeline__blocks" aria-hidden="true">
                    {Array.from({ length: arch.n_layer }, (_, layer) => (
                      <span key={layer} className="pipeline__block" />
                    ))}
                  </span>
                </>
              ) : (
                label(stage)
              );
            return (
              <li key={stage} className="pipeline__item">
                {index > 0 ? (
                  <span className="pipeline__arrow" aria-hidden="true">
                    →
                  </span>
                ) : null}
                {section ? (
                  <button type="button" className={className} data-no-explain="navigation" aria-current={here ? "step" : undefined} onClick={() => onGo(section)}>
                    {content}
                  </button>
                ) : (
                  <span className={`${className} pipeline__stage--off`}>{content}</span>
                )}
              </li>
            );
          })}
        </ol>
      </nav>
    </div>
  );
}

export interface ChosenTokenProps {
  tokens: Token[];
  position: number;
  onSelectPosition: (position: number) => void;
}

/** The chosen token, "Token 3 of 9", with buttons to choose its neighbours. */
export function ChosenToken({ tokens, position, onSelectPosition }: ChosenTokenProps) {
  const token = tokens[position];
  if (!token) return null;
  return (
    <div className="pipeline__token" role="group" aria-label="Chosen token">
      <button type="button" className="button button--small" data-no-explain="selection" onClick={() => onSelectPosition(position - 1)} disabled={position === 0} aria-label="Choose the previous prompt token">
        ‹
      </button>
      <span className="pipeline__token-text">
        Token <span className="num">{partNumber(position)}</span> of <span className="num">{positionRange(tokens.length)}</span>: <code>{exactText(token.text)}</code>
      </span>
      <button
        type="button"
        className="button button--small"
        data-no-explain="selection"
        onClick={() => onSelectPosition(position + 1)}
        disabled={position === tokens.length - 1}
        aria-label="Choose the next prompt token"
      >
        ›
      </button>
    </div>
  );
}
