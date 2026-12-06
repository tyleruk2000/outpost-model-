import type { APIRequestContext } from "@playwright/test";

export async function until<T>(read: () => Promise<T>, done: (value: T) => boolean): Promise<T> {
  for (let i = 0; i < 200; i++) {
    const value = await read();
    if (done(value)) return value;
    await new Promise(resolve => setTimeout(resolve, 200));
  }
  throw new Error("Timed out waiting for the lab.");
}

/**
 * A dataset, a character tokeniser and a bigram count model, made through the lab's own
 * API; returns that model's ID. Other specs share the data folder and leave their own count
 * models (some on text whose every piece starts a word, or none does), so a screen that
 * defaults to the first saved model must be told to use this one.
 */
export async function countModel(request: APIRequestContext): Promise<string> {
  const text = "the cat sat on the mat. a dog ran to the cat and the hat sat on a mat. ".repeat(40);
  const dataset = await (await request.post("/api/datasets", { data: { name: "Classic fixture", private: false, sources: [{ type: "text", title: "Cats", text }] } })).json();
  await until(async () => (await request.get(`/api/datasets/${dataset.id}`)).json(), d => d.status === "ready");
  const tokeniser = await (await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } })).json();
  await until(async () => (await request.get(`/api/tokenisers/${tokeniser.id}`)).json(), t => t.status === "ready");
  const job = await (await request.post("/api/ngram/fit", { data: { dataset_id: dataset.id, tokeniser_id: tokeniser.id, order: 2 } })).json();
  const done = await until(async () => (await request.get(`/api/ngram/jobs/${job.job_id}`)).json(), j => j.state !== "running");
  if (done.state !== "completed") throw new Error(`The count model was not fitted: ${JSON.stringify(done)}`);
  return done.result.model_id;
}
