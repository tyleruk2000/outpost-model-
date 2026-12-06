"""Recompute the Outpost recorder's body sizes and token totals for one exchange from its saved files.

From the checkout root:

  python3 examples/reproduce_by_hand/recorder_exchange.py <lab data folder>/captures/<capture id>

Reads the capture's manifest.json and its first exchange's request and response files.
A native Ollama response is one JSON object per line; the token totals are on the line
that carries them, the same fields the recorder reads (server/modellab/recorder/protocol.py).
"""

import json
import sys
from pathlib import Path

capture = Path(sys.argv[1])  # <lab data>/captures/<capture id>
manifest = json.loads((capture / "manifest.json").read_text())
exchange = manifest["exchanges"][0]
request = (capture / exchange["request_file"]).read_bytes()
response = (capture / exchange["response_file"]).read_bytes()
print("request bytes:", len(request), " response bytes:", len(response))
events = [json.loads(line) for line in response.splitlines() if line.strip()]  # native Ollama: one JSON object per line
final = next(event for event in reversed(events) if "prompt_eval_count" in event)
print("prompt_eval_count:", final["prompt_eval_count"], " eval_count:", final["eval_count"], " done_reason:", final["done_reason"])
print("visible reply:", "".join(e.get("message", {}).get("content", "") for e in events))
