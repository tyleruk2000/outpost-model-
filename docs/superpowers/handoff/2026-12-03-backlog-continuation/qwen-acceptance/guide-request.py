import sys
import time
from pathlib import Path

from lab_lifecycle import LocalLab, require

practice = Path(sys.argv[1]).resolve(strict=True)
port = int(sys.argv[2]) if len(sys.argv) > 2 else 18321
lab = LocalLab(port)
# A client wait limit, not a change to the server's resource or stage limits.
lab.deadline = time.monotonic() + 1800
system = lab.request("/api/system")
require(system["network"] is False, "Use the separate local practice lab.")
require(Path(system["data_dir"]).resolve() == practice,
        "The listener does not match the practice folder.")
assets = lab.request("/api/chat-tuning/assets/use-local", {}, admission=True)
require(assets["status"] == "ready", str(assets))
revision = assets["asset_revision"]
check = lab.request("/api/chat-tuning/devices/check", {
    "asset_revision": revision, "device": "cpu",
})
print("Device check:", check["observed_device"], check["dtype"],
      "probe result", check["probe_result"], flush=True)
prepared = lab.request("/api/chat-tuning/prepare", {"asset_revision": revision})
print("Preparation:", prepared["preparation_revision"], flush=True)
print("Training row IDs:", [row["id"] for row in prepared["rows"]], flush=True)
run = lab.request("/api/chat-tuning/runs", {
    "preparation_revision": prepared["preparation_revision"], "device": "cpu",
}, admission=True)
print("New run:", run["id"], flush=True)
while True:
    run = lab.request("/api/runs/" + run["id"])
    if run["status"] == "finished":
        break
    require(run["status"] in {"queued", "running"}, str(run))
    time.sleep(min(0.2, lab.remaining()))
evidence = lab.request("/api/chat-tuning/runs/" + run["id"])
print("Saved steps:", evidence["saved_steps"])
print("Comparison:", evidence["comparison_status"], evidence["comparison_reason"])
comparison = lab.request("/api/chat-tuning/runs/" + run["id"] + "/comparison")
print("Saved comparison response:", comparison["status"], comparison["reason"])
if comparison["result"] is not None:
    print("Exact comparison receipt:", comparison["result"]["receipt_revision"])
print("Read this run:", f"http://127.0.0.1:{port}/train/chat-tuning?run={run['id']}")
