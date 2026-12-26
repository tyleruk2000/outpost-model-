import { useSyncExternalStore } from "react";

let required = false;
let generation = 0;

export function sessionGeneration() { return generation; }
export function accessRequired() { return required; }
const listeners = new Set<() => void>();

export function requireAccess(value: boolean) {
  if (required === value) return;
  required = value;
  if (!value) generation++;
  for (const notify of listeners) notify();
}

function subscribe(notify: () => void) {
  listeners.add(notify);
  return () => { listeners.delete(notify); };
}

export function useAccessRequired() {
  return useSyncExternalStore(subscribe, accessRequired);
}
