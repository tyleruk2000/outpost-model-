/**
 * The lab's one way to delete something: preview exactly what will go, then confirm
 * exactly that (ticket lab-hhq.4; the server half is `server/modellab/deletion.py`).
 *
 * 1. The opener asks the server what one deletion would remove. Nothing changes.
 * 2. The preview lists every item with its files and size, measured now, and what still
 *    uses each one. While anything uses an item, or work is running on it, the delete
 *    button is not offered: deleting evidence a saved record points at would break it.
 * 3. "Delete what is listed" sends back the preview's token; the server deletes only
 *    if the listing is still exactly the same, and says what it removed (and any earlier
 *    confirmed deletion, cut short, that it finished first).
 *
 * Keyboard: opening the preview moves focus to it, a region named by its question (in a
 * layout effect, before paint, so a fast reply cannot race it); Escape or "Keep it"
 * closes it and gives focus back to the opener; after a deletion, focus goes to the
 * line saying what went. While something still uses an item the delete button stays in
 * view but cannot be pressed, with the reason beside it.
 *
 * A screen that has its own server route and registered buttons passes `opener` and
 * `deleteButton` render functions with its own literal control ids; otherwise the
 * shared `components.deletion.*` entries are used.
 */

import { type KeyboardEvent, type ReactNode, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { Explained } from "./ControlHelp";
import { formatBytes, formatCount } from "./format";
import { ErrorState, Loading } from "./StateViews";
import { TableScroll } from "./TableScroll";
import "./ConfirmDeletion.css";

/** One thing a deletion removes (server: `deletion.Item.public`). */
export interface DeletionItem {
  id: string;
  name: string;
  /** What kind of record it is, in words ("practice attempt"). */
  kind?: string;
  /** Its place inside the lab's data folder, when the server says. */
  path?: string;
  files?: number | null;
  bytes: number | null;
  /** Saved records that still point at it, in words. */
  used_by?: string[];
}

/** What one deletion would remove (server: `deletion.preview`). */
export interface DeletionPreview {
  items: DeletionItem[];
  bytes: number | null;
  files?: number | null;
  /** Saved records that use the whole of what is listed, not one item, in words. */
  used_by?: string[];
  /** Work running on it now, as a clause ("A search is reading it"); the delete is refused until it ends. */
  working?: string | null;
  /** What the deletion also removes outside the lab's data folder, in words, with the size
   * the lab recorded where it has one, not measured now (a run's copy in the archive folder,
   * its weights on a named location; server: `Kind.elsewhere`). */
  elsewhere?: string[];
  token?: string;
}

/** What the server reports it removed. */
export interface DeletionResult {
  files?: number;
  bytes?: number;
  /** Places of earlier confirmed removals, cut short, that this confirmation finished first (server: `deletion.sweep`). */
  finished?: string[];
  /** A recorder capture taken out of the history whose files are not all removed yet (server: `RecorderService.delete`). */
  cleanup_pending?: boolean;
}

/** The preview and confirmation routes of a kind registered with `modellab.deletion`. */
export function serverDeletion(kind: string, id: string) {
  const path = `/api/deletions/${encodeURIComponent(kind)}/${encodeURIComponent(id)}`;
  return {
    load: () => api.get<DeletionPreview>(path),
    confirm: (preview: DeletionPreview) => api.post<DeletionResult>(path, { token: preview.token }),
  };
}

const usersOf = (preview: DeletionPreview) => [...new Set([...(preview.used_by ?? []), ...preview.items.flatMap(item => item.used_by ?? [])])];

/** "3 files, 12 kB" or "12 kB", or "size unknown". */
function sizeWords(files: number | null | undefined, bytes: number | null): string {
  const size = bytes == null ? "size unknown" : formatBytes(bytes);
  return files == null ? size : `${formatCount(files)} ${files === 1 ? "file" : "files"}, ${size}`;
}

export interface ConfirmDeletionProps {
  /** The opener's words when the default opener is used ("Delete this attempt"). */
  label?: string;
  /** The question above the listing ("Delete this practice attempt?"). */
  title: string | ((preview: DeletionPreview) => string);
  /** What the deletion means, in plain words, above the listing. */
  describe?: (preview: DeletionPreview) => ReactNode;
  /** What stays, in plain words, below the listing. */
  keeps?: ReactNode;
  load: () => Promise<DeletionPreview>;
  confirm: (preview: DeletionPreview) => Promise<DeletionResult | unknown>;
  /** Runs after the server has confirmed the deletion. */
  onDeleted?: (preview: DeletionPreview, result: DeletionResult | unknown) => void;
  /** The opener is drawn but not offered, with this reason beside it. */
  unavailable?: string | null;
  /** The heading level of the question (default 3). */
  level?: 3 | 4;
  /** A screen's own opener: call `open` to preview. */
  opener?: (open: () => void, busy: boolean) => ReactNode;
  /** A screen's own delete button: call `remove` to confirm. */
  deleteButton?: (remove: () => void, disabled: boolean, pending: boolean) => ReactNode;
  /** The words when the preview lists nothing (default: it is already gone). */
  emptyText?: string;
  /** The words for a deletion the server confirmed. */
  doneText?: (preview: DeletionPreview, result: DeletionResult | unknown) => string;
  /** Told when the preview opens (loading or shown) and when it closes, so a screen can
   * hold back its own work that would make the preview stale (the Machines screen's timed checks). */
  onOpenChange?: (open: boolean) => void;
}

type Phase = { at: "closed" } | { at: "loading" } | { at: "failed"; error: unknown } | { at: "shown"; preview: DeletionPreview };

export function ConfirmDeletion(props: ConfirmDeletionProps) {
  const { title, describe, keeps, load, confirm, onDeleted, unavailable, level = 3, opener, deleteButton, doneText, emptyText, onOpenChange } = props;
  const [phase, setPhase] = useState<Phase>({ at: "closed" });
  const [pending, setPending] = useState(false);
  const [removeError, setRemoveError] = useState<unknown>(null);
  const [done, setDone] = useState<string | null>(null);
  const openerBox = useRef<HTMLSpanElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const doneLine = useRef<HTMLParagraphElement>(null);
  const headingId = useId();
  const whyId = useId();
  const heldId = useId();
  const asked = useRef(0);

  const open = () => {
    const call = ++asked.current;
    setDone(null);
    setRemoveError(null);
    setPhase({ at: "loading" });
    load().then(
      preview => { if (asked.current === call) setPhase({ at: "shown", preview }); },
      error => { if (asked.current === call) setPhase({ at: "failed", error }); },
    );
  };
  const close = () => {
    asked.current++;
    setPhase({ at: "closed" });
    setRemoveError(null);
    openerBox.current?.querySelector<HTMLElement>("button, a")?.focus();
  };
  const preview = phase.at === "shown" ? phase.preview : null;
  const users = preview ? usersOf(preview) : [];
  const outside = preview?.elsewhere ?? [];
  const empty = !preview || (preview.items.length === 0 && outside.length === 0);
  const blocked = empty || users.length > 0 || Boolean(preview?.working);
  const remove = () => {
    if (!preview || blocked || pending) return;
    setPending(true);
    setRemoveError(null);
    confirm(preview).then(
      result => {
        setPending(false);
        setPhase({ at: "closed" });
        const words = doneText?.(preview, result) ?? deletionDone(preview, result);
        setDone(words);
        onDeleted?.(preview, result);
      },
      error => { setPending(false); setRemoveError(error); },
    );
  };

  const isOpen = phase.at !== "closed";
  const openChange = useRef(onOpenChange);
  openChange.current = onOpenChange;
  useEffect(() => { openChange.current?.(isOpen); }, [isOpen]);

  // Focus before paint, so the question is where the keyboard is the moment it appears.
  useLayoutEffect(() => { if (phase.at === "shown") panel.current?.focus(); }, [phase.at]);
  useLayoutEffect(() => { if (done) doneLine.current?.focus(); }, [done]);

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape" && !pending) {
      event.preventDefault();
      close();
    }
  };
  const busy = phase.at === "loading" || pending;
  const Heading = level === 4 ? "h4" : "h3";
  // Only a listing whose items say what uses each one has the "Still used by" column.
  const perItemUsers = preview?.items.some(item => item.used_by !== undefined) ?? false;
  const heldBack = !preview ? null : empty ? (emptyText ?? "Nothing to delete: it is already gone.")
    : preview.working ? `${preview.working}, so this cannot be deleted now. Wait for that to finish, then preview again.`
    : users.length > 0 ? `Still used by ${users.join(", ")}. ${users.length === 1 ? "That record points" : "Those records point"} at what is listed and would break without it, so it cannot be deleted until ${users.length === 1 ? "that one is" : "those are"} deleted first. Or keep it.`
    : null;

  return (
    <div className="confirm-deletion">
      <span ref={openerBox} className="confirm-deletion__opener">
        {opener ? opener(open, busy || Boolean(unavailable)) : (
          <Explained action="components.deletion.preview">
            {control => <button {...control} type="button" className="button button--small" disabled={busy || Boolean(unavailable)}
              aria-describedby={unavailable ? `${control["aria-describedby"]} ${whyId}` : control["aria-describedby"]}
              onClick={open}>{props.label ?? "Delete"}</button>}
          </Explained>
        )}
      </span>
      {unavailable ? <p className="confirm-deletion__why" id={whyId}>{unavailable}</p> : null}
      {done ? <p className="confirm-deletion__done" role="status" tabIndex={-1} ref={doneLine}>{done}</p> : null}
      {phase.at === "loading" ? <Loading label="Listing what would be deleted" /> : null}
      {phase.at === "failed" ? <ErrorState error={phase.error} retry={open} /> : null}
      {preview ? (
        <div className="confirm-deletion__panel confirm-block" role="region" aria-labelledby={headingId} tabIndex={-1} ref={panel} onKeyDown={onKeyDown}>
          <Heading className="confirm-deletion__title confirm-block__title" id={headingId}>
            {typeof title === "function" ? title(preview) : title}
          </Heading>
          {describe ? <div className="confirm-deletion__describe">{describe(preview)}</div> : null}
          {preview.items.length > 0 ? (
            <TableScroll label="What would be deleted">
              <table className="data-table confirm-deletion__table">
                <caption>What would be deleted, measured now</caption>
                <thead>
                  <tr>
                    <th scope="col">Item</th>
                    <th scope="col" className="data-table__num">Size</th>
                    {perItemUsers ? <th scope="col">Still used by</th> : null}
                  </tr>
                </thead>
                <tbody>
                  {preview.items.map(item => (
                    <tr key={`${item.kind ?? ""}/${item.id}`}>
                      <th scope="row">
                        {item.name}
                        {item.path ? <code className="confirm-deletion__path">{item.path}</code> : null}
                      </th>
                      <td className="data-table__num" data-label="Size">{sizeWords(item.files, item.bytes)}</td>
                      {perItemUsers ? <td data-label="Still used by">{item.used_by?.length ? item.used_by.join(", ") : "Nothing"}</td> : null}
                    </tr>
                  ))}
                </tbody>
                {preview.items.length > 1 ? (
                  <tfoot>
                    <tr>
                      <th scope="row">Together</th>
                      <td className="data-table__num" data-label="Size">{sizeWords(preview.files, preview.bytes)}</td>
                      {perItemUsers ? <td aria-hidden="true" /> : null}
                    </tr>
                  </tfoot>
                ) : null}
              </table>
            </TableScroll>
          ) : null}
          {outside.length > 0 ? <>
            <p className="confirm-deletion__elsewhere-title" id={`${headingId}-elsewhere`}>Also deleted, outside the lab's data folder (sizes as the lab recorded them, not measured now):</p>
            <ul className="confirm-deletion__elsewhere" aria-labelledby={`${headingId}-elsewhere`}>
              {outside.map(words => <li key={words}>{words}</li>)}
            </ul>
          </> : null}
          {heldBack ? <p className="confirm-deletion__held" id={heldId} role="status">{heldBack}</p> : null}
          {keeps ? <div className="confirm-deletion__keeps">{keeps}</div> : null}
          {!blocked ? <p>It cannot be undone.</p> : null}
          <div className="confirm-deletion__buttons">
            {!empty ? (deleteButton ? deleteButton(remove, pending || blocked, pending) : (
              <Explained action="components.deletion.confirm">
                {control => <button {...control} type="button" className="button confirm-deletion__delete" disabled={pending || blocked}
                  aria-describedby={heldBack ? `${control["aria-describedby"]} ${heldId}` : control["aria-describedby"]}
                  onClick={remove}>{pending ? "Deleting…" : "Delete what is listed"}</button>}
              </Explained>
            )) : null}
            <button type="button" className="button" data-no-explain="disclosure" disabled={pending} onClick={close}>
              Keep it
            </button>
          </div>
          {removeError != null ? <ErrorState error={removeError} retry={open} /> : null}
        </div>
      ) : null}
    </div>
  );
}

/** The words saying what a confirmed deletion removed, for a screen that shows them itself
 * (when the record that held the question is gone with the deletion). */
export function deletionDone(preview: DeletionPreview, result: DeletionResult | unknown): string {
  const reported = (result ?? {}) as DeletionResult;
  const bytes = typeof reported.bytes === "number" ? reported.bytes : preview.bytes;
  const files = typeof reported.files === "number" ? reported.files : preview.files;
  const names = preview.items.map(item => item.name);
  const what = names.length <= 3 ? names.join(", ") : `${names.slice(0, 2).join(", ")} and ${formatCount(names.length - 2)} more`;
  const outside = preview.elsewhere ?? [];
  const also = outside.length === 0 ? "" : names.length === 0 ? outside.join("; ") : `, and ${outside.join("; ")}`;
  const finished = reported.finished?.length ?? 0;
  const earlier = finished === 0 ? "" : ` First, the lab finished ${formatCount(finished)} earlier ${finished === 1 ? "deletion" : "deletions"} that had been confirmed and then cut short.`;
  return names.length === 0 ? `Deleted ${also}.${earlier}` : `Deleted ${what} (${sizeWords(files, bytes)})${also}.${earlier}`;
}
