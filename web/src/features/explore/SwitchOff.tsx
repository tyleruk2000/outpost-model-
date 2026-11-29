/**
 * Switching parts of the model off (an *ablation*), and saying so wherever it counts.
 *
 * - `SwitchOffControls`: a layers × heads grid of toggles, an MLP toggle per layer
 *   (for a model that has MLPs) and a whole-block toggle, what replaces a part (zeros
 *   or its average over the prompt), and "Put everything back".
 * - `DamagedBanner`: while anything is off, the parts switched off as asked, what the
 *   server actually switched off (its echo, blocks expanded) and its note on the mode,
 *   word for word.
 *
 * What is off lives in the address (`off=`, `mode=`, see `ablation.ts`), so the
 * screen's owner holds it and these only show and change it.
 */

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useId } from "react";
import type { AblationMode, AblationRequest, ArchInfo, SwitchedOff } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { countApplied, isOff, partName, toggle } from "./ablation";
import { oddsQuery, type PromptInputs } from "./queries";
import "./attribution.css";

/** "Switch off layer 1, head 2": what a toggle does, as its name. */
export function switchName(part: SwitchedOff): string {
  const name = partName(part);
  return `Switch off ${name.charAt(0).toLowerCase()}${name.slice(1)}`;
}

/** What replaces a part, in words. */
const MODE_WORDS: Record<AblationMode, string> = { zero: "zeros", mean: "its average over the prompt" };

/** A list of names in a sentence: "a", "a and b", "a, b and c". */
function listed(names: string[]): string {
  return names.length <= 1 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** The parts asked for that this model does not have, in a sentence; null for none. */
export function droppedNote(dropped: SwitchedOff[]): string | null {
  if (dropped.length === 0) return null;
  return `This model has no ${listed(dropped.map(partName))}: ${dropped.length === 1 ? "it is" : "they are"} left out.`;
}

export interface SwitchOffControlsProps {
  arch: ArchInfo;
  off: SwitchedOff[];
  mode: AblationMode;
  onChange: (off: SwitchedOff[]) => void;
  onMode: (mode: AblationMode) => void;
}

export function SwitchOffControls({ arch, off, mode, onChange, onMode }: SwitchOffControlsProps) {
  const name = useId();
  const layers = Array.from({ length: arch.n_layer }, (_, layer) => layer);
  const heads = Array.from({ length: arch.n_head }, (_, head) => head);
  const hasMlp = arch.has_mlp !== false;

  const cell = (part: SwitchedOff) => {
    const pressed = isOff(off, part);
    // A part inside a block that is off goes back on with the block.
    const inBlock = part.kind !== "block" && off.some((one) => one.kind === "block" && one.layer === part.layer);
    return (
      <td key={`${part.kind}-${part.kind === "head" ? part.head : ""}`}>
        <button
          type="button"
          className={pressed ? "switch-grid__toggle switch-grid__toggle--off" : "switch-grid__toggle"}
          aria-label={switchName(part)}
          aria-pressed={pressed}
          disabled={inBlock}
          title={inBlock ? `Off with block ${part.layer + 1}` : undefined}
          onClick={() => onChange(toggle(off, part))}
        >
          {pressed ? "off" : "on"}
        </button>
      </td>
    );
  };

  return (
    <div className="switch-off">
      <TableScroll label="Parts to switch off">
        <table className="switch-grid">
          <caption className="visually-hidden">Parts to switch off</caption>
          <thead>
            <tr>
              <th scope="col">Layer</th>
              {heads.map((head) => (
                <th key={head} scope="col">
                  Head {head + 1}
                </th>
              ))}
              {hasMlp ? <th scope="col">MLP</th> : null}
              <th scope="col">Whole block</th>
            </tr>
          </thead>
          <tbody>
            {layers.map((layer) => (
              <tr key={layer}>
                <th scope="row" className="num">
                  {layer + 1}
                </th>
                {heads.map((head) => cell({ kind: "head", layer, head }))}
                {hasMlp ? cell({ kind: "mlp", layer }) : null}
                {cell({ kind: "block", layer })}
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      {hasMlp ? null : (
        <p className="explore-panel__note">
          This model was trained without MLP layers, so there is no MLP to switch off; a whole block here is its heads and its attention bias.
        </p>
      )}
      <div className="switch-off__actions">
        <fieldset className="switch-off__mode">
          <legend className="field__label">Replace each part switched off with</legend>
          {(["zero", "mean"] as const).map((one) => (
            <label key={one} className="switch-off__choice">
              <input type="radio" name={name} value={one} checked={mode === one} onChange={() => onMode(one)} />
              {one === "zero" ? "Zeros" : "Its average over the prompt"}
            </label>
          ))}
        </fieldset>
        <button type="button" className="button button--small" disabled={off.length === 0} onClick={() => onChange([])}>
          Put everything back
        </button>
      </div>
    </div>
  );
}

export interface DamagedBannerProps {
  inputs: PromptInputs;
  position: number;
  /** What is switched off and how, as the requests send it. */
  ablation: AblationRequest;
  /** Parts the address named that this model does not have. */
  dropped: SwitchedOff[];
  onPutBack: () => void;
}

export function DamagedBanner({ inputs, position, ablation, dropped, onPutBack }: DamagedBannerProps) {
  const heading = useId();
  // The same request as the odds panel's, so the echo costs nothing more.
  const query = useQuery({ ...oddsQuery(inputs, position, 1, null, ablation), placeholderData: keepPreviousData });
  const asked = ablation.components.length;
  const note = droppedNote(dropped);
  const echo = query.data?.result.ablation;

  return (
    <section className="damaged" aria-labelledby={heading}>
      <div className="damaged__top">
        <h2 className="damaged__title" id={heading}>
          The model is damaged
        </h2>
        <button type="button" className="button button--small" onClick={onPutBack}>
          Put everything back
        </button>
      </div>
      <p>
        <span className="num">{formatCount(asked)}</span> {asked === 1 ? "part" : "parts"} switched off, each replaced by {MODE_WORDS[ablation.mode]}. The next-token odds and Step
        through use the damaged model; the other panels, the attribution bars and Compare show the whole model.
      </p>
      <ul className="damaged__parts" aria-label="Switched off">
        {ablation.components.map((part) => (
          <li key={partName(part)} className="damaged__part">
            {partName(part)}
          </li>
        ))}
      </ul>
      {note ? <p className="damaged__dropped">{note}</p> : null}
      {query.isPending ? (
        <Loading label="Asking the server what it switched off" />
      ) : query.isError ? (
        <ErrorState error={query.error} retry={() => void query.refetch()} />
      ) : echo ? (
        <div className={query.isPlaceholderData ? "damaged__echo damaged__echo--stale" : "damaged__echo"}>
          <p>
            The server switched off {countApplied(echo.components)} (<span className="num">{formatCount(echo.count)}</span> {echo.count === 1 ? "part" : "parts"}).
          </p>
          <p className="damaged__note">{echo.note}</p>
          <details className="damaged__details">
            <summary>Every part the server switched off</summary>
            <ul>
              {echo.components.map((part) => (
                <li key={`${part.kind}-${part.layer}-${part.head}`}>{partName(part)}</li>
              ))}
            </ul>
          </details>
        </div>
      ) : (
        <ErrorState error={new Error("The server did not say what it switched off.")} />
      )}
    </section>
  );
}
