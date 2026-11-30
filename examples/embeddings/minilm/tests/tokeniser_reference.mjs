import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [modulePath, assets] = process.argv.slice(2);

function verified(path, size, digest) {
  const bytes = readFileSync(path);
  if (bytes.length !== size || createHash("sha256").update(bytes).digest("hex") !== digest) {
    throw new Error("A reference input differs from the pin.");
  }
  return bytes;
}

// Export used by the worker's import. Bytes verified against the pinned
// pnpm lock's content-addressed package index before this copy was staged.
verified(modulePath, 98937, "1c4a848f86156201c033d6cd08c4cf81ae1088552acec3367f31ef086edf5af0");
const { Tokenizer } = await import(pathToFileURL(modulePath));
const tokeniser = new Tokenizer(
  JSON.parse(verified(join(assets, "tokenizer.json"), 711661,
    "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0")),
  JSON.parse(verified(join(assets, "tokenizer_config.json"), 366,
    "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3")),
);
const vocab = Array.from({ length: 30522 }, (_, id) => tokeniser.id_to_token(id));
const vocabSha256 = createHash("sha256").update(vocab.join("\n")).digest("hex");
const controls = JSON.parse(readFileSync(0, "utf8"));
const rows = controls.map(text => {
  // Same string operation and encode call as the pinned worker.
  const prefix = text.length > 50_000 ? text.slice(0, 50_000) : text;
  return { ids: tokeniser.encode(prefix).ids, omitted: text.length - prefix.length };
});
process.stdout.write(JSON.stringify({ rows, vocabSha256 }));
