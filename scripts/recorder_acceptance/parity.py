"""Compare identified independent observations with stopped recorder evidence."""
import hashlib
import json
import re

from .observer import LIMIT


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _load(root):
    rows = {}
    files = set()
    for path in root.glob("*.json"):
        key = path.stem
        need(re.fullmatch("[a-f0-9]{32}", key), "Invalid observed connection name.")
        row = json.loads(path.read_text())
        need(row["connection"] == key, "Mismatched observation connection.")
        files.add(path.name)
        for kind in ("request", "response"):
            body = root / (key + "." + kind)
            files.add(body.name)
            data = _bytes(body)
            summary = row[kind]
            need(not summary["error"] and summary["bytes"] == len(data) and summary["sha256"] == digest(data),
                 f"{key} {kind} observer error or corrupted representation.")
        rows[key] = row
    need(files == {p.name for p in root.iterdir()}, "Unfinished or unknown observer files.")
    return rows


def _bytes(path):
    with path.open("rb") as file:
        data = file.read(LIMIT + 1)
    need(len(data) <= LIMIT, "Body exceeds acceptance retention limit.")
    return data


def compare(manifest, cap, root):
    relay, backend = (_load(root / role) for role in ("relay", "recorder"))
    need(relay.keys() == backend.keys(), "Missing connection at one socket boundary.")
    by_exchange = {row["exchange"]: key for key, row in backend.items()}
    entries = manifest["exchanges"]
    need(len(entries) == len(by_exchange) == len(backend) and set(by_exchange) == {e["id"] for e in entries},
         "Missing, extra or ambiguous exchange identity.")
    result = []
    for exchange in entries:
        eid, route = exchange["id"], exchange["path"]
        key = by_exchange[eid]
        row = {"exchange": eid, "connection": key, "turn": exchange["turn_id"], "route": route,
               "state": exchange["state"], "method": exchange["method"], "status": exchange["status"]}
        summaries = [relay[key], backend[key]]
        for observed, target in zip(summaries, [f"/capture/{manifest['id']}{route}", route], strict=True):
            need(observed["request"].get("method") == exchange["method"] and observed["request"].get("target") == target,
                 f"{eid} request method/route differ.")
            # A partial response can stop before this boundary sees a status.
            status = observed["response"].get("status")
            need(status == exchange["status"] or status is None and exchange["state"] in ("partial", "interrupted", "cancelled"),
                 f"{eid} response status differs.")
        for kind in ("request", "response"):
            bodies = [_bytes(root / "relay" / (key + "." + kind)), _bytes(cap / (eid + "." + kind)),
                      _bytes(root / "recorder" / (key + "." + kind))]
            need(len(bodies[1]) == exchange[kind + "_bytes"], f"{eid} saved byte count differs.")
            partial = (exchange["state"] in ("cancelled", "interrupted", "partial", "failed")
                       and not all(o[kind]["complete"] for o in summaries))
            if partial:
                # A reply flows backend → saved file → relay; a request flows the other way.
                prefixes = bodies if kind == "response" else bodies[::-1]
                need(all(long.startswith(short) for short, long in zip(prefixes, prefixes[1:])),
                     f"{eid} {kind} partial prefix differs.")
            else:
                need(all(o[kind]["complete"] for o in summaries), f"{eid} {kind} HTTP framing incomplete.")
                need(bodies[0] == bodies[1] == bodies[2], f"{eid} {kind} bytes differ.")
            row[kind] = {"comparison":"partial" if partial else "complete", "common_prefix_bytes":min(map(len, bodies)),
                         **{name: {"bytes":len(data), "sha256":digest(data), "framing_complete":complete}
                            for name, data, complete in zip(("relay", "saved", "recorder"), bodies,
                                (relay[key][kind]["complete"], None, backend[key][kind]["complete"]), strict=True)}}
        result.append(row)
    return result
