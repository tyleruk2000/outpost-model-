/** Text to start the tokeniser page with, so it is never blank. */

/** Used when the dataset has no sentence to offer (or cannot be read). */
export const FALLBACK_TEXT = "The quick brown fox jumps over the lazy dog.";

/**
 * The first sentence of ordinary prose in a dataset's preview: paragraphs that look
 * like Markdown headings, lists, quotes, tables or code are passed over, and a
 * sentence cut off by the end of the preview is not used.
 */
export function sampleSentence(preview: string): string {
  for (const paragraph of preview.split(/\n\s*\n/)) {
    const text = paragraph.trim().replace(/\s+/g, " ");
    if (text === "" || /^([#>|`*+-]|\d+\.)/.test(text)) continue;
    const sentence = text.match(/^.*?[.!?](?= |$)/)?.[0];
    if (sentence && sentence.length >= 12) return sentence.length > 200 ? sentence.slice(0, 200) : sentence;
  }
  return FALLBACK_TEXT;
}
