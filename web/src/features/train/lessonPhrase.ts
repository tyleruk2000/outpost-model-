/**
 * The phrase a learner writes before the short training experiment, carried to its run's
 * page so the comparison starts from it. It is kept in this browser tab only
 * (`sessionStorage`); when storage is blocked the run page simply starts empty.
 */
const key = (runId: string) => `modellab:lesson-phrase:${runId}`;

export function keepLessonPhrase(runId: string, phrase: string): void {
  try {
    if (phrase.trim()) sessionStorage.setItem(key(runId), phrase);
  } catch { /* storage blocked: the run page starts with an empty box */ }
}

export function readLessonPhrase(runId: string): string {
  try {
    return sessionStorage.getItem(key(runId)) ?? "";
  } catch {
    return "";
  }
}
