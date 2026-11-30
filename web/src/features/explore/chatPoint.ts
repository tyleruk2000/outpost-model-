/** Keep the most recently opened local Chat input in this tab, outside browser history. */
export interface ChatPoint { confirmed: boolean; run: string; step: number; ids: number[] | null; text: string | null; revision: string | null }
let current: { key: string; point: ChatPoint } | null = null;
export function rememberChatPoint(key: string, point: ChatPoint) { current = { key, point }; }
export function findChatPoint(key: string, run: string | null, step: number | null) {
  return current?.key === key && current.point.run === run && current.point.step === step ? current.point : null;
}
export function forgetChatPoint() { current = null; }
