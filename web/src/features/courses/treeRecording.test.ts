/** The recorded model tree the fine-tuning lesson falls back on is the one the model tree guide reports, number for number. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { RECORDED_TREE } from "./treeRecording";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const guide = fs.readFileSync(path.join(root, "docs/concepts/model-tree.md"), "utf8");

describe("the recorded model tree", () => {
  it("matches the guide's table of sizes, learned and changed numbers and held-back losses", () => {
    const table = guide.slice(guide.indexOf("## Measured on this computer"));
    const rows = [...table.matchAll(/^\| ([^|]+) \| ([\d,]+) B \| ([\d,]+) \| ([\d,]+) \| ([\d.]+) \|$/gm)]
      .map(([, name, bytes, learned, changed, loss]) => ({ name: name!.trim(), bytes: Number(bytes!.replace(/,/g, "")), learned: Number(learned!.replace(/,/g, "")), changed: Number(changed!.replace(/,/g, "")), loss: Number(loss) }));
    expect(rows).toHaveLength(7);
    const order = ["base", "fine_tune", "adapter", "merged", "average", "int8", "int4"];
    rows.forEach((row, index) => {
      const node = RECORDED_TREE.nodes.find(each => each.id === order[index])!;
      expect({ name: row.name, bytes: node.file_bytes, learned: node.learned, changed: node.changed, loss: Number(node.held_back_loss.toFixed(4)) }).toEqual(row);
    });
    expect(table).toContain("on 6 December 2026");
    expect(table).toContain("Apple M2 Max");
    expect(RECORDED_TREE.parameters).toBe(28480);
    expect(RECORDED_TREE.merge_check.within).toBe(true);
  });
});
