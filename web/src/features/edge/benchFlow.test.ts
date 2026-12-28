import { expect, it } from "vitest";
import { benchFlow } from "./benchFlow";
import type { Bench } from "./edgeApi";
import { median } from "./edgeMath";
import fixture from "./edgeFixture.json";

const bench = fixture.bench as unknown as Bench;
const f32 = bench.variants.find(variant => variant.id === "f32")!;

it("draws one box an operation, in the bench's order, each with one figure from the saved record", () => {
  const flow = benchFlow(bench, f32);
  expect(flow.mode).toBe("recorded");
  expect(flow.nodes.map(node => node.id)).toEqual(["write", "quality", "read", "start", "receive", "build", "first", "later"]);
  for (const node of flow.nodes) expect(node.figures).toHaveLength(1);
  const repetitions = f32.timing!.repetitions!;
  const figure = (id: string) => flow.nodes.find(node => node.id === id)!.figures![0]!;
  expect(figure("write").value).toBe(f32.file_bytes);
  const quality = bench.quality[bench.runs[0]!.run_id] as { variants: Record<string, { top_token_agreement: number }> };
  expect(figure("quality").value).toBe(quality.variants.f32!.top_token_agreement);
  expect(figure("start").value).toBe(median(repetitions.map(row => row.new_process_ms)));
  expect(figure("build").value).toBe(median(repetitions.map(row => row.model_built_ms)));
  expect(figure("later").value).toBe(median(repetitions.flatMap(row => row.warm.map(reply => reply.later_tokens_ms))));
  expect(flow.edges.map(edge => [edge.from, edge.to])).toEqual(flow.nodes.slice(1).map((node, index) => [flow.nodes[index]!.id, node.id]));
});

it("skips the timing boxes of a variant that was not timed, with the record's reason and no figure", () => {
  const untimed = { ...f32, timing: { device: "mps" as const, unavailable: "PyTorch's dynamic 8-bit layers run on the CPU only." } };
  const flow = benchFlow(bench, untimed);
  const start = flow.nodes.find(node => node.id === "start")!;
  expect(start.state).toBe("skipped");
  expect(start.stateNote).toBe("PyTorch's dynamic 8-bit layers run on the CPU only.");
  expect(start.figures![0]!.value).toBeNull();
  expect(flow.nodes.find(node => node.id === "write")!.state).toBe("done");
});
