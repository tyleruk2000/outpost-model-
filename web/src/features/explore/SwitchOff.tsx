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

import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useId, useState } from "react";
import type { AblationMode, AblationRequest, ArchInfo, SwitchedOff } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { appliedEffect, countApplied, isOff, listed, partName, toggle } from "./ablation";
import { oddsQuery, type PromptInputs } from "./queries";
import "./attribution.css";

/** "Switch off layer 0, head 1": what a toggle does, as its name (parts count from 0). */
export function switchName(part: SwitchedOff): string {
  const name = partName(part);
  return `Switch off ${name.charAt(0).toLowerCase()}${name.slice(1)}`;
}

/** What replaces a part, in words. */
const MODE_WORDS: Record<AblationMode, string> = { zero: "zeros", mean: "its average over the prompt" };

export interface SwitchOffControlsProps {
  arch: ArchInfo;
  off: SwitchedOff[];
  /** The server's odds response confirms the selected edits were applied. */
  applied: boolean;
  mode: AblationMode;
  onChange: (off: SwitchedOff[]) => void;
  onMode: (mode: AblationMode) => void;
}

export function SwitchOffControls({ arch, off, applied, mode, onChange, onMode }: SwitchOffControlsProps) {
  const name = useId();
  const toggleHelp = useExplained("explore.switch_off.toggle", "action");
  const toggleHelpId = toggleHelp.help.describedId;
  const modeHelp = useExplained("explore.switch_off.mode");
  // Shown at once: the address, which holds the mode, catches up a moment later.
  const [shownMode, setShownMode] = useState(mode);
  useEffect(() => setShownMode(mode), [mode]);
  const blocksOff = off.filter((one) => one.kind === "block").map((one) => one.layer);
  const layers = Array.from({ length: arch.n_layer }, (_, layer) => layer);
  const heads = Array.from({ length: arch.n_head }, (_, head) => head);
  const hasMlp = arch.has_mlp !== false;

  const cell = (part: SwitchedOff) => {
    const selected = isOff(off, part);
    const effect = selected && applied;
    const state = effect ? "now off" : selected ? "selected, still on" : "now on";
    // Remove a whole-block selection using its own control.
    const inBlock = part.kind !== "block" && off.some((one) => one.kind === "block" && one.layer === part.layer);
    return (
      <td key={`${part.kind}-${part.kind === "head" ? part.head : ""}`}>
        <button
          type="button"
          data-action="explore.switch_off.toggle"
          aria-describedby={toggleHelpId}
          className={`switch-grid__toggle${effect ? " switch-grid__toggle--off" : selected ? " switch-grid__toggle--selected" : ""}`}
          // The visible state is in the name too ("…, now off"), and why a toggle cannot be used.
          aria-label={`${switchName(part)}, ${state}${inBlock ? `, with block ${part.layer}` : ""}`}
          aria-pressed={selected}
          disabled={inBlock}
          onClick={() => onChange(toggle(off, part))}
        >
          {effect ? "off" : selected ? "Selected" : "on"}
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
                  Head {head}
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
                  {layer}
                </th>
                {heads.map((head) => cell({ kind: "head", layer, head }))}
                {hasMlp ? cell({ kind: "mlp", layer }) : null}
                {cell({ kind: "block", layer })}
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      <ControlHelp {...toggleHelp.help} />
      {blocksOff.length ? (
        <p className="explore-panel__note">
          The heads{hasMlp ? " and MLP" : ""} of {blocksOff.length === 1 ? "block" : "blocks"} {listed(blocksOff.map(String))}
          {applied ? " are off with the whole block. Switch the block back on to restore them." : " are selected with the whole block. Remove the block selection to choose them one by one."}
        </p>
      ) : null}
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
              <input
                type="radio"
                data-explain="explore.switch_off.mode"
                aria-describedby={modeHelp.help.describedId}
                name={name}
                value={one}
                checked={shownMode === one}
                onChange={() => {
                  setShownMode(one);
                  onMode(one);
                }}
              />
              {one === "zero" ? "Zeros" : "Its average over the prompt"}
            </label>
          ))}
          <ControlHelp {...modeHelp.help} />
        </fieldset>
        <Explained action="explore.switch_off.reset">
          {control => <button {...control} type="button" className="button button--small" disabled={off.length === 0} onClick={() => onChange([])}>
            Put everything back
          </button>}
        </Explained>
      </div>
    </div>
  );
}

export interface DamagedBannerProps {
  inputs: PromptInputs;
  position: number;
  /** What is switched off and how, as the requests send it. */
  ablation: AblationRequest;
  /** In sentences, what the address asked for that is not sent. */
  notes: string[];
  onPutBack: () => void;
}

export function DamagedBanner({ inputs, position, ablation, notes, onPutBack }: DamagedBannerProps) {
  const heading = useId();
  // The odds panel shares this request while its sampling controls are at their defaults.
  const query = useQuery({ ...oddsQuery(inputs, position, 1, null, ablation), placeholderData: keepPreviousData });
  const asked = ablation.components.length;
  const echo = query.isPlaceholderData || query.isError ? undefined : query.data?.result.ablation;
  const effect = echo ? appliedEffect(echo) : null;

  return (
    <section className="damaged" aria-labelledby={heading}>
      <div className="damaged__top">
        <h2 className="damaged__title" id={heading}>
          {echo ? "The model is damaged" : "Requested model edits"}
        </h2>
        <Explained action="explore.switch_off.reset">
          {control => <button {...control} type="button" className="button button--small" onClick={onPutBack}>
            Put everything back
          </button>}
        </Explained>
      </div>
      <p>
        <span className="num">{formatCount(asked)}</span> {asked === 1 ? "part" : "parts"} {echo ? "switched off" : "selected"}, each {echo ? "replaced" : "to be replaced"} by {MODE_WORDS[ablation.mode]}.
        {echo ? "The next-token odds and Step through use these edits. " : ""}
        The other panels, the attribution bars and Compare show the whole model.
      </p>
      <ul className="damaged__parts" aria-label={echo ? "Switched off" : "Requested edits"}>
        {ablation.components.map((part) => (
          <li key={partName(part)} className="damaged__part">
            {partName(part)}
          </li>
        ))}
      </ul>
      {notes.map((note) => (
        <p key={note} className="damaged__dropped">
          {note}
        </p>
      ))}
      {query.isPending || query.isPlaceholderData ? (
        <Loading label="Asking the server what it switched off" />
      ) : query.isError ? (
        <ErrorState error={query.error} retry={() => void query.refetch()} />
      ) : echo && effect ? (
        <div className="damaged__echo">
          <p>
            {echo.mode === "mean" ? "The server replaced " : "The server switched off "}
            {countApplied(effect.changed)} (<span className="num">{formatCount(effect.changed.length)}</span> {effect.changed.length === 1 ? "part" : "parts"})
            {echo.mode === "mean" ? " by their average over the prompt" : ""}.
            {effect.unchanged.length
              ? ` ${listed(effect.unchanged.map((part, index) => {
                  const name = partName(part);
                  return index === 0 ? name : name.charAt(0).toLowerCase() + name.slice(1);
                }))} ${effect.unchanged.length === 1 ? "is" : "are"} left as ${effect.unchanged.length === 1 ? "it is" : "they are"}: the same at every token, so ${effect.unchanged.length === 1 ? "its" : "each one's"} average is itself.`
              : ""}
          </p>
          <p className="damaged__note">{echo.note}</p>
          <details className="damaged__details">
            <summary>Every part the server {echo.mode === "mean" ? "replaced" : "switched off"}</summary>
            <ul>
              {effect.changed.map((part) => (
                <li key={`${part.kind}-${part.layer}-${part.head}`}>{partName(part)}</li>
              ))}
              {effect.unchanged.map((part) => (
                <li key={`${part.kind}-${part.layer}-${part.head}`}>{partName(part)}: named, but left as it is</li>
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
