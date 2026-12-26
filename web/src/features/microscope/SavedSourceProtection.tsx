import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import type { SavedModelFormat } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { runPath } from "../../api/runQueries";
import { canReadSavedEvidence, type MicroscopeSelection } from "./selection";
import { BUSY_RETRY_DELAYS_MS } from "./useSavedObservations";

const base = "/api/saved-source-protection";
const renewalMs = 30_000;
const engagementMs = 90_000;
const tokenPattern = /^[A-Za-z0-9_-]{32}$/;
export const maxProtectedSources = 6;

export type ProtectionSource = MicroscopeSelection & { format: SavedModelFormat };
type LeaseReply = { lease: string; expires_in_ms: number };
type ReceiptReply = { receipt: string; expires_in_ms: number };
type Lease = {
  tab: string;
  token: string;
  expires: number;
  engaged: number;
  checkAfter: number;
  visibilityEpoch: number;
  renewing: boolean;
  renewTimer?: number;
};
type Phase = "idle" | "checking" | "protected" | "paused" | "unavailable";
const unavailableWords = "Protection is unavailable. Check the selected saved steps and try again.";
// Protect asks the lab nothing unless this tab is the one in use, and drops a check that is
// still running when the tab stops being used; either way the page says nothing was protected.
const inactiveWords = "Nothing is protected: this tab is not active. Select it and try again.";
const stoppedWords = "Nothing is protected: this tab stopped being active before the check finished. Try again.";
let tabToken: string | undefined;
let acquiring = false;

function tab() {
  tabToken ??= btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(24))))
    .replaceAll("+", "-").replaceAll("/", "_");
  return tabToken;
}

function validExpiry(value: number, maximum: number) {
  return Number.isSafeInteger(value) && value > 0 && value <= maximum;
}

function cancelRenewal(lease: Lease) {
  window.clearTimeout(lease.renewTimer);
  lease.renewTimer = undefined;
}

function isBusy(error: unknown) {
  return error instanceof ApiError && error.code === "model_state_busy";
}

/** Resolves after `ms`, or at once if the check is cancelled first. */
function pause(ms: number, signal: AbortSignal) {
  return new Promise<void>(resolve => {
    if (signal.aborted) return resolve();
    const timer = window.setTimeout(done, ms);
    signal.addEventListener("abort", done, { once: true });
    function done() { window.clearTimeout(timer); signal.removeEventListener("abort", done); resolve(); }
  });
}

function release(tab: string, lease: string) {
  void api.post(`${base}/release`, { tab, lease }).catch(() => {});
}

export function uniqueProtectionSources(sources: ProtectionSource[]) {
  const identified = new Map(sources.map(source => [JSON.stringify([source.runId, source.step, source.format, source.revision]), source]));
  return [...identified.values()];
}

export function SavedSourceProtection({ sources, authorise }: { sources: readonly ProtectionSource[]; authorise?: () => boolean }) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [reason, setReason] = useState<string>();
  const live = useRef<Lease | null>(null);
  const pending = useRef<AbortController | null>(null);
  const expiryTimer = useRef<number | undefined>(undefined);
  const confirm = sources.some(source => source.confirmPrivate);

  const discard = useCallback(() => {
    window.clearTimeout(expiryTimer.current);
    expiryTimer.current = undefined;
    pending.current?.abort();
    pending.current = null;
    const lease = live.current;
    live.current = null;
    if (lease) {
      cancelRenewal(lease);
      release(lease.tab, lease.token);
    }
  }, []);

  const unavailable = useCallback((error?: unknown) => {
    discard();
    setReason(error instanceof ApiError && error.code === "checkpoint_protection_capacity"
      ? "Protection is full. Release another saved selection or try later."
      : isBusy(error) ? "Another saved step is still being read. Try again when it finishes."
        : unavailableWords);
    setPhase("unavailable");
  }, [discard]);

  const expired = useCallback(() => {
    discard();
    setReason("Protection expired. Check the selected saved steps again.");
    setPhase("unavailable");
  }, [discard]);

  const armExpiry = useCallback((lease: Lease) => {
    window.clearTimeout(expiryTimer.current);
    expiryTimer.current = window.setTimeout(() => {
      if (live.current === lease) expired();
    }, Math.max(0, lease.expires - performance.now()));
  }, [expired]);

  const visible = useCallback(() => document.visibilityState === "visible" && document.hasFocus(), []);
  const renew = useCallback(async function refresh(lease: Lease) {
    if (lease !== live.current || lease.renewing || !visible()) return;
    const now = performance.now();
    if (now >= lease.expires) return expired();
    if (!canReadSavedEvidence(authorise)) return unavailable();
    if (now - lease.engaged >= engagementMs) { setPhase("paused"); return; }
    if (now < lease.checkAfter) {
      if (lease.renewTimer === undefined) {
        lease.renewTimer = window.setTimeout(() => {
          lease.renewTimer = undefined;
          void refresh(lease);
        }, lease.checkAfter - now);
      }
      return;
    }
    cancelRenewal(lease);
    const visibilityEpoch = lease.visibilityEpoch;
    lease.renewing = true;
    setPhase("checking");
    try {
      const reply = await api.post<LeaseReply>(`${base}/renew`, { tab: lease.tab, lease: lease.token, confirm_private: confirm });
      if (lease !== live.current) return;
      if (!canReadSavedEvidence(authorise) || reply.lease !== lease.token || !validExpiry(reply.expires_in_ms, 90_000)) {
        return unavailable();
      }
      lease.expires = now + reply.expires_in_ms;
      const responded = performance.now();
      if (responded >= lease.expires) return expired();
      lease.checkAfter = responded + renewalMs;
      armExpiry(lease);
      setPhase(visible() && visibilityEpoch === lease.visibilityEpoch ? "protected" : "paused");
    } catch (error) {
      if (lease === live.current) unavailable(error);
    } finally {
      lease.renewing = false;
    }
    if (lease === live.current) void refresh(lease);
  }, [armExpiry, authorise, confirm, expired, unavailable, visible]);

  useEffect(() => {
    setPhase("idle");
    function inactive() {
      const request = pending.current;
      if (request) {
        request.abort();
        pending.current = null;
        setReason(stoppedWords);
        setPhase("unavailable");
      }
      if (live.current) {
        live.current.visibilityEpoch++;
        cancelRenewal(live.current);
        setPhase("paused");
      }
    }
    function engage() {
      const lease = live.current;
      if (!lease || !visible()) return;
      const now = performance.now();
      const returning = now - lease.engaged >= engagementMs;
      lease.engaged = now;
      if (returning) void renew(lease);
    }
    function returning() {
      const lease = live.current;
      if (!visible()) { inactive(); return; }
      if (lease) {
        setPhase("paused");
        lease.engaged = performance.now();
        void renew(lease);
      }
    }
    function leave() { discard(); setPhase("idle"); }
    document.addEventListener("visibilitychange", returning);
    window.addEventListener("focus", returning);
    window.addEventListener("blur", inactive);
    window.addEventListener("pagehide", leave);
    window.addEventListener("pointerdown", engage);
    window.addEventListener("keydown", engage);
    return () => {
      document.removeEventListener("visibilitychange", returning);
      window.removeEventListener("focus", returning);
      window.removeEventListener("blur", inactive);
      window.removeEventListener("pagehide", leave);
      window.removeEventListener("pointerdown", engage);
      window.removeEventListener("keydown", engage);
      discard();
    };
  }, [discard, renew, visible]);

  async function protect() {
    if (pending.current || live.current) return;
    function refuse(words: string) {
      setReason(words);
      setPhase("unavailable");
    }
    if (!visible()) { refuse(inactiveWords); return; }
    if (!canReadSavedEvidence(authorise)) { refuse(unavailableWords); return; }
    function waitForPrevious() { refuse("The previous protection check is still finishing. Try again."); }
    if (acquiring) { waitForPrevious(); return; }
    const controller = new AbortController();
    pending.current = controller;
    setPhase("checking");
    const signal = controller.signal;
    let ownsAcquire = false;
    const stillCurrent = () => pending.current === controller && visible() && canReadSavedEvidence(authorise, signal);
    // A check this page abandoned says why, unless it was cancelled or replaced, whose
    // owner has already said what happened.
    const abandoned = () => {
      if (pending.current !== controller) return;
      pending.current = null;
      refuse(visible() ? unavailableWords : stoppedWords);
    };
    try {
      const token = tab();
      const receipts = [];
      for (const source of sources) {
        if (!stillCurrent()) return abandoned();
        // The server reads one saved model at a time and refuses a receipt at once while
        // another read runs (this page's own, for instance): wait and ask again with the same
        // bounded back-off as the other saved model reads, `BUSY_RETRY_DELAYS_MS`.
        let receipt: ReceiptReply | undefined;
        for (const delay of [...BUSY_RETRY_DELAYS_MS, null]) {
          try {
            receipt = await api.post<ReceiptReply>(`${runPath(source.runId)}/model-state/protection-receipt`, {
              tab: token, step: source.step, format: source.format, expected_revision: source.revision, confirm_private: source.confirmPrivate,
            }, { signal });
            break;
          } catch (error) {
            if (delay === null || !isBusy(error)) throw error;
          }
          await pause(delay, signal);
          if (!stillCurrent()) return abandoned();
        }
        if (receipt === undefined) throw new Error("Invalid receipt");
        if (!tokenPattern.test(receipt.receipt) || !validExpiry(receipt.expires_in_ms, 30_000)) throw new Error("Invalid receipt");
        receipts.push(receipt.receipt);
      }
      if (!stillCurrent()) return abandoned();
      if (acquiring) { waitForPrevious(); return; }
      acquiring = ownsAcquire = true;
      const started = performance.now();
      // The server has one lease per tab. Serialise requests across view changes
      // so a cancelled acquisition cannot overwrite a newer view's protection.
      // Read a late granted token so even a cancelled or unmounted view can release it.
      const result = await api.post<LeaseReply>(`${base}/acquire`, { tab: token, receipts, confirm_private: confirm });
      if (!tokenPattern.test(result.lease)) throw new Error("Invalid lease");
      if (!stillCurrent() || !validExpiry(result.expires_in_ms, 90_000) || performance.now() >= started + result.expires_in_ms) {
        release(token, result.lease);
        if (stillCurrent()) unavailable();
        else abandoned();
        return;
      }
      const lease = { tab: token, token: result.lease, engaged: started,
        expires: started + result.expires_in_ms, checkAfter: performance.now() + renewalMs, visibilityEpoch: 0, renewing: false };
      live.current = lease;
      armExpiry(lease);
      setPhase("protected");
      void renew(lease);
    } catch (error) {
      if (stillCurrent()) unavailable(error);
      else abandoned();
    } finally {
      if (ownsAcquire) acquiring = false;
      if (pending.current === controller) pending.current = null;
    }
  }

  if (sources.length > maxProtectedSources) return <p role="status">Choose up to six saved steps to protect together.</p>;
  return <section aria-label="Saved step protection" className="prompt-actions">
    {phase === "idle" || phase === "unavailable"
      ? <Explained action="microscope.protection.protect">
        {control => <button {...control} className="button button--small" type="button" onClick={() => void protect()}>Protect these saved steps</button>}
      </Explained>
      : <Explained action="microscope.protection.release">
        {control => <button {...control} className="button button--small" type="button" onClick={() => { discard(); setPhase("idle"); }}>
          {phase === "checking" && !live.current ? "Cancel protection" : "Release protection"}
        </button>}
      </Explained>}
    {phase !== "idle" && <span role="status">{phase === "protected"
      ? `${sources.length} saved ${sources.length === 1 ? "step" : "steps"} protected while this tab is active.`
      : phase === "paused" ? "Protection renewal paused. The next check runs while this view is active."
        : phase === "checking" ? "Checking saved step protection…" : reason}</span>}
  </section>;
}
