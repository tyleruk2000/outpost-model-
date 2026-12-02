import type { Coordinates } from "../embeddings/embeddingsApi";
import { rotate, type Camera } from "../embeddings/plotCamera";
import { architecturePath, type ArchitectureModel, type ArchitectureNode } from "./architectureModel";

export const spatialWidth = 560;
export const spatialHeight = 300;

type Box = { node: ArchitectureNode; position: Coordinates; parent?: string; index: number };
const faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
const corners: Coordinates[] = [
  [-0.72, -0.38, -0.49], [0.72, -0.38, -0.49], [-0.72, 0.38, -0.49], [0.72, 0.38, -0.49],
  [-0.72, -0.38, 0.49], [0.72, -0.38, 0.49], [-0.72, 0.38, 0.49], [0.72, 0.38, 0.49],
];

export function projectArchitecture(model: ArchitectureModel, selected: string | undefined, camera: Camera) {
  const path = selected ? architecturePath(model.nodes, selected) : [];
  const branch = path.at(-1);
  const children = branch?.children.length ? branch.children : path.at(-2)?.children ?? [];
  const parent = branch?.children.length ? branch.id : path.at(-2)?.id;
  const boxes: Box[] = [];
  function addRow(nodes: readonly ArchitectureNode[], childRow: boolean) {
    const count = Math.min(64 - boxes.length, nodes.length);
    for (const [index, node] of nodes.slice(0, count).entries()) {
      const width = Math.min(7, count);
      const x = (index % width - (width - 1) / 2) * 1.85;
      const y = (childRow ? -1.65 : children.length ? 0.9 : 0) - Math.floor(index / width) * 1.12;
      const z = (childRow ? 1 : 0) + Math.floor(index / width) * 0.8;
      boxes.push({ node, position: [x, y, z], index: boxes.length + 1,
        ...(childRow && parent ? { parent: path[0]!.id } : {}) });
    }
  }
  addRow(model.nodes, false);
  addRow(children, true);
  const radius = Math.max(1, ...boxes.map(box => Math.hypot(...box.position) + 1));
  const scale = 130 / radius * camera.zoom;
  function project(point: Coordinates): Coordinates {
    const [x, y, z] = rotate(point, camera, 3);
    return [spatialWidth / 2 + x * scale + camera.x, spatialHeight / 2 - y * scale + camera.y, z];
  }
  const projected = boxes.map(box => ({ ...box, centre: project(box.position) }));
  const surfaces = projected.flatMap(box => {
    const points = corners.map(([x, y, z]) => project([x + box.position[0], y + box.position[1], z + box.position[2]]));
    return faces.map((face, index) => {
      const vertices = face.map(i => points[i]!);
      return { box, index, depth: vertices.reduce((sum, point) => sum + point[2], 0) / face.length,
        points: vertices.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" ") };
    });
  }).sort((a, b) => a.depth - b.depth || a.box.index - b.box.index || a.index - b.index);
  return { projected, surfaces, path, children };
}
