"""The Hub lesson's model process: one CLIPSeg run, asked on stdin, answered on stdout.

The lab starts it as `python -I -B child.py` inside its sandbox. Protocol 1:

- stdin, one JSON line: `{"protocol": 1, "model_dir", "image", "phrases",
  "deadline_seconds", "output_dir"}`;
- stdout, one JSON line: `{"protocol": 1, "ok": true, "image_width", "image_height",
  "grid": 352, "phrases", "token_counts", "logits_min", "logits_max", "stages",
  "versions", "classes"}`, with the scores in `<output_dir>/maps.f32` (float32
  little-endian, row by row, phrases x 352 x 352); or `{"protocol": 1, "ok": false,
  "code", "detail"}`, where `detail` is a fixed sentence for the code, never a phrase, a
  path or a library's message. The reply never carries the picture's EXIF or any other
  metadata.

Anything else (a malformed request, an unexpected error) ends the process with a non-zero
code and no reply. It refuses to start if a Hugging Face token is in its environment. It
ends itself with exit code 3 when `deadline_seconds` plus 10 seconds have passed, or when
its parent process changes (the lab has gone), checked every second.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

PROTOCOL = 1
GRACE_SECONDS = 10.0
REQUEST_LIMIT = 65_536
REQUEST_KEYS = {"protocol", "model_dir", "image", "phrases", "deadline_seconds", "output_dir"}
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
DEADLINE_EXIT = 3


def _watch(parent: int, deadline: list[float | None]) -> None:
    while True:
        time.sleep(1.0)
        limit = deadline[0]
        if os.getppid() != parent or (limit is not None and time.monotonic() > limit):
            os._exit(DEADLINE_EXIT)


def _read_request() -> dict:
    line = sys.stdin.buffer.readline(REQUEST_LIMIT + 1)
    if len(line) > REQUEST_LIMIT or not line.endswith(b"\n"):
        raise ValueError("request too long or incomplete")
    request = json.loads(line)
    if not isinstance(request, dict) or set(request) != REQUEST_KEYS:
        raise ValueError("request keys")
    if request["protocol"] != PROTOCOL:
        raise ValueError("protocol")
    if not all(isinstance(request[k], str) for k in ("model_dir", "image", "output_dir")):
        raise ValueError("paths")
    phrases = request["phrases"]
    if not isinstance(phrases, list) or not all(isinstance(p, str) for p in phrases):
        raise ValueError("phrases")
    seconds = request["deadline_seconds"]
    if isinstance(seconds, bool) or not isinstance(seconds, int | float) or not 0 < seconds < math.inf:
        raise ValueError("deadline")
    return request


def main() -> int:
    if any(name in os.environ for name in TOKEN_VARIABLES):
        print("Refused: a Hugging Face token is in this process's environment.", file=sys.stderr)
        return 2
    parent = os.getppid()
    if parent == 1:  # the lab went before this process even started its watch
        return DEADLINE_EXIT
    deadline: list[float | None] = [None]
    threading.Thread(target=_watch, args=(parent, deadline), daemon=True).start()

    request = _read_request()
    deadline[0] = time.monotonic() + float(request["deadline_seconds"]) + GRACE_SECONDS

    # `python -I` leaves this folder off the path; the module beside this file is the one run.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    reply_stream = sys.stdout
    sys.stdout = sys.stderr  # nothing a library prints can reach the reply
    from clipseg_segment import SegmentError, quiet_libraries, segment

    quiet_libraries()
    try:
        result = segment(Path(request["model_dir"]), Path(request["image"]), request["phrases"])
    except SegmentError as error:
        reply = {"protocol": PROTOCOL, "ok": False, "code": error.code, "detail": str(error)}
    else:
        maps = Path(request["output_dir"]) / "maps.f32"
        with maps.open("xb") as handle:
            handle.write(result.probabilities.astype("<f4", copy=False).tobytes(order="C"))
        reply = {
            "protocol": PROTOCOL, "ok": True,
            "image_width": result.image_width, "image_height": result.image_height,
            "grid": result.grid, "phrases": len(request["phrases"]),
            "token_counts": result.token_counts,
            "logits_min": result.logits_min, "logits_max": result.logits_max,
            "stages": [{"name": s.name, "seconds": s.seconds, "shapes": s.shapes,
                        "dtypes": s.dtypes} for s in result.stages],
            "versions": result.versions, "classes": result.classes,
        }
    reply_stream.write(json.dumps(reply, ensure_ascii=True, allow_nan=False) + "\n")
    reply_stream.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
