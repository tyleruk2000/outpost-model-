"""A stand-in for `examples/hub_models/child.py` in the server's tests: it speaks protocol 1
with the standard library only, so the supervisor and the run routes are tested on any
computer, without the optional environment, the model or `sandbox-exec`.

Its first phrase says what to do (the tests choose it):

- anything else: answer like the real child, with every score 0.25;
- "refuse": refuse as the child does for an unreadable picture;
- "crash": exit 7 without a reply; "exit 2" and "exit 3": exit with that code;
- "load": sleep as if loading the weights, with a grandchild in its group (its PID in
  output/grandchild.pid), until it is ended;
- "reply then hang": answer, then keep running;
- "big reply": a reply over 64 KiB; "bad reply": a line that is not JSON;
- "big maps": a scores file larger than the phrases need;
- "nan maps", "negative maps": a scores file of the right size holding a NaN, or -1;
- "allocate": hold about 300 MB, then sleep;
- "write": write 80 MB into output/, then sleep;
- "burst": write 80 MB into output/ as fast as it can, then answer and exit at once;
- "env": write its environment's names, the values of the Hub variables and its file-size
  limit (RLIMIT_FSIZE) to output/env.json, then answer.
"""

import json
import os
import subprocess
import sys
import time

GRID = 352


def answer(request, phrases):
    with open(os.path.join(request["output_dir"], "maps.f32"), "xb") as handle:
        handle.write(b"\x00\x00\x80\x3e" * (len(phrases) * GRID * GRID))  # 0.25 as float32
    stage = {"seconds": 0.01, "shapes": {}, "dtypes": {}}
    reply = {"protocol": 1, "ok": True, "image_width": 64, "image_height": 48, "grid": GRID,
             "phrases": len(phrases), "token_counts": [3] * len(phrases), "logits_min": [-1.5] * len(phrases),
             "logits_max": [-1.0] * len(phrases),
             "stages": [{"name": name, **stage} for name in ("load_processor", "load_model", "prepare", "call", "post")],
             "versions": {"python": "stand-in"}, "classes": {"tokenizer": "StandIn", "image_processor": "StandIn"}}
    reply["stages"][2]["shapes"] = {"pixel_values": [len(phrases), 3, GRID, GRID]}
    reply["stages"][2]["dtypes"] = {"pixel_values": "torch.float32"}
    sys.stdout.write(json.dumps(reply) + "\n")
    sys.stdout.flush()


def main():
    request = json.loads(sys.stdin.readline())
    phrases = request["phrases"]
    output = request["output_dir"]
    mode = phrases[0]
    if mode == "refuse":
        print(json.dumps({"protocol": 1, "ok": False, "code": "picture_unreadable", "detail": "x"}), flush=True)
        return 0
    if mode == "crash":
        return 7
    if mode in ("exit 2", "exit 3"):
        return int(mode[-1])
    if mode == "load":
        grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        with open(os.path.join(output, "grandchild.pid"), "w") as handle:
            handle.write(str(grandchild.pid))
        time.sleep(120)
        return 0
    if mode == "reply then hang":
        answer(request, phrases)
        time.sleep(120)
        return 0
    if mode == "big reply":
        print("x" * 70_000, flush=True)
        return 0
    if mode == "bad reply":
        print("not json", flush=True)
        return 0
    if mode == "big maps":
        answer(request, phrases)
        with open(os.path.join(output, "maps.f32"), "ab") as handle:
            handle.write(b"\0" * 1024)
        return 0
    if mode in ("nan maps", "negative maps"):
        answer(request, phrases)
        with open(os.path.join(output, "maps.f32"), "r+b") as handle:
            handle.seek(4 * 1000)
            handle.write(b"\x00\x00\xc0\x7f" if mode == "nan maps" else b"\x00\x00\x80\xbf")
        return 0
    if mode == "allocate":
        held = bytearray(300 * 1024 * 1024)
        held[::4096] = b"\1" * len(held[::4096])
        time.sleep(120)
        return 0
    if mode == "write":
        with open(os.path.join(output, "filler"), "wb") as handle:
            handle.write(b"\0" * (80 * 1024 * 1024))
        time.sleep(120)
        return 0
    if mode == "burst":
        # Between two of the supervisor's checks: write 80 MB (keeping going past any
        # refused write), then answer and exit at once.
        with open(os.path.join(output, "filler"), "wb") as handle:
            for _ in range(80):
                try:
                    handle.write(b"\0" * (1024 * 1024))
                    handle.flush()
                except OSError:
                    break
        answer(request, phrases)
        return 0
    if mode == "env":
        with open(os.path.join(output, "env.json"), "w") as handle:
            json.dump({"names": sorted(os.environ), "HF_HOME": os.environ.get("HF_HOME"),
                       "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                       "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
                       "RLIMIT_FSIZE": list(__import__("resource").getrlimit(__import__("resource").RLIMIT_FSIZE))},
                      handle)
    answer(request, phrases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
