/** Removes the temporary data folder the suite's server used. */

import { rmSync } from "node:fs";

export default function teardown(): void {
  const dataDir = process.env.MODELLAB_E2E_DATA;
  if (dataDir) rmSync(dataDir, { recursive: true, force: true });
}
