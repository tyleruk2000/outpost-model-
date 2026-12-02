import type { Coordinates } from "./embeddingsApi";

export type Dimension = 2 | 3;
export type Camera = Readonly<{ yaw: number; pitch: number; zoom: number; x: number; y: number }>;
export const homeCamera: Camera = { yaw: -0.56, pitch: 0.32, zoom: 1, x: 0, y: 0 };
const rotation = 0.17;
const pan = 12;

type Move = "left" | "right" | "up" | "down" | "zoom-in" | "zoom-out" | "reset";

function bounded(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

export function rotate(point: Coordinates, { yaw, pitch }: Camera, dimension: Dimension): Coordinates {
  if (dimension === 2) return [point[0], point[1], 0];
  const [x, y, z] = point;
  const horizontal = x * Math.cos(yaw) + z * Math.sin(yaw);
  const away = z * Math.cos(yaw) - x * Math.sin(yaw);
  return [horizontal, y * Math.cos(pitch) - away * Math.sin(pitch), y * Math.sin(pitch) + away * Math.cos(pitch)];
}

export function offset(camera: Camera, x: number, y: number, panOnly: boolean): Camera {
  if (panOnly) return { ...camera, x: bounded(camera.x + x, -240, 240), y: bounded(camera.y + y, -240, 240) };
  return { ...camera, yaw: (camera.yaw + x) % (2 * Math.PI), pitch: bounded(camera.pitch + y, -Math.PI / 2, Math.PI / 2) };
}

export function moveCamera(camera: Camera, command: Move, dimension: Dimension, panOnly = false): Camera {
  if (command === "reset") return homeCamera;
  if (command === "zoom-in" || command === "zoom-out") {
    return { ...camera, zoom: bounded(camera.zoom * (command === "zoom-in" ? 1.25 : 0.8), 0.5, 8) };
  }
  const moving = dimension === 2 || panOnly;
  const step = moving ? pan : rotation;
  const x = command === "left" ? -step : command === "right" ? step : 0;
  const y = command === "up" ? -step : command === "down" ? step : 0;
  return offset(camera, x, y, moving);
}

export const cameraKeys: Record<string, Move> = {
  ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up", ArrowDown: "down",
  "+": "zoom-in", "=": "zoom-in", "-": "zoom-out", Home: "reset",
};
