/**
 * Features that run only on macOS say so plainly on any other system (lab-9bu).
 *
 * Chat-model fine-tuning, GPT-2 fine-tuning, the MiniLM ONNX export and the rerun on
 * Evaluate encoder start their worker under macOS's `sandbox-exec`, which keeps it
 * offline; the two fine-tuning workers are also pinned to the Mac their numbers were
 * measured on. On Linux, in the lab's Docker image or anywhere else, they cannot run,
 * so the screen says that instead of offering set-up steps that cannot succeed.
 * `GET /api/system` names the operating system (`platform.system()`) and whether
 * `compose.yaml` marked the lab as running in a container (`MODELLAB_CONTAINER=1`).
 */
import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { systemQuery } from "../api/queries";
import { Empty } from "./StateViews";

/** The operating system the lab runs on, once known; `null` while unknown. */
export function useHostSystem(): { system: string; container: boolean } | null {
  const system = useQuery(systemQuery);
  const name = system.data?.operating_system;
  return name ? { system: name, container: system.data?.container === true } : null;
}

/** True only when the lab is known to run on something other than macOS. */
export function useNotMac(): boolean {
  const host = useHostSystem();
  return host !== null && host.system !== "Darwin";
}

/** What the person sees in place of a macOS-only feature on another system. */
export function MacOnly({ feature, why }: { feature: string; why: ReactNode }) {
  const host = useHostSystem();
  if (host === null || host.system === "Darwin") return null;
  const where = host.container ? `${host.system}, inside a Docker container` : host.system;
  return <Empty title="Not available on this computer"
    hint={<>This lab is running on {where}. {feature} runs only on macOS: {why} This does not affect the rest of the lab.</>} />;
}
