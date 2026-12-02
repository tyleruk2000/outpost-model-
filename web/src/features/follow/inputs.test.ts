import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { readLessonInputs } from "./inputs";
const source = { runId: 'abcdefabcdef', step: 0, revision: 'a'.repeat(64), confirmPrivate: false };
it('retains the entire 32-position row, including UTF-8 bytes across a page boundary', async () => {
  const bytes = Array.from({ length: 33 }, (_, i) => i === 23 ? 'c3' : i === 24 ? 'a9' : i === 0 ? '61 62' : '61');
  const fetch = fakeFetch({ 'POST /api/model-targets/read': init => {
    const column = JSON.parse(String(init?.body)).selection.column;
    const width = Math.min(24, 32-column);
    const inputs = Array.from({ length: width }, (_, i) => column+i);
    return { body: { source: { run_id: source.runId, step: 0, revision: source.revision }, mode: 'next_batch', split: 'train',
      tokeniser: { type: 'bpe', sha256: 'b'.repeat(64) }, dataset: { stream_ids_sha256: 'c'.repeat(64) },
      saved_shape: [1,32], shown_shape: [1,width], next_batch: { status: 'reproduced' },
      rows: [{ batch_row: 0, stream_start: 11, column, inputs, targets: inputs.map(i => i+1), ids: [...inputs,column+width],
        pieces: [...inputs,column+width].map(i => ({ id:i, text: i===23||i===24?'�':'a', bytes_hex: bytes[i], kind:'piece' })), decoded_text:'partial' }],
      mask: { enabled:true, input_positions:32, positions:inputs, visible_counts:inputs.map(i=>i+1), cells:inputs.map(q=>inputs.map(k=>k<=q)) } } };
  } });
  const result = await readLessonInputs(source, { mode:'next_batch', split:'train', row:0,column:0 }, new AbortController().signal);
  expect(result.rows[0]!.inputs).toHaveLength(32);
  expect(result.rows[0]!.decoded_text).toBe('ab'+'a'.repeat(22)+'é'+'a'.repeat(8));
  expect(result.mask.cells[31]).toEqual(Array(32).fill(true));
  expect(fetch).toHaveBeenCalledTimes(2);
});
