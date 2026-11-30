"""Compile the reviewed local Outpost documentation pin into weak heading pairs."""

import hashlib
import os
import selectors
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from .corpus import (
    MAX_PASSAGES, MAX_SOURCE_BYTES, CorpusSettings, Evidence, Exclusion, Family,
    Judgement, Query, SelectionPolicy, extract_section, freeze, invalid, inventory_digest,
    inventory_passage_ids, normalise, sections, sha, source_record, trigrams, near, utf8, words,
)
from .store import _folder, collection, read_bounded, strict_json

PIN = "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92"
POLICY_SHA = "1c928beeab9b7a974ec0f6f1f3050c286d0e5e862c55217831c3806c99cca8d5"
DESTINATION = "outpost-docs"
NAMESPACE = "outpost-docs"
LABEL = "Pinned Outpost documentation"
WEAK = Evidence(kind="weak_heading", label="Outpost documentation headings · weak-heading-v1")
STAGE_COMMAND = ("uv run --project server --offline --no-sync python examples/embeddings/prepare.py "
                 "--data-dir <lab-data-dir> stage-outpost --repo <trusted-local-checkout>")


@lru_cache(maxsize=1)
def _policy():
    raw = Path(__file__).with_name("outpost-selection.json").read_bytes()
    if sha(raw) != POLICY_SHA:
        raise invalid("embedding_outpost_policy", "The bundled Outpost selection does not match its reviewed checksum.",
                      "Restore the lab's reviewed installation before preparing Outpost documentation.", 409)
    policy = strict_json(raw)
    if policy["source"]["git_revision"] != PIN:
        raise invalid("embedding_outpost_policy", "The bundled Outpost revision is invalid.", status=409)
    return raw, policy


def _git_oid(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw, usedforsecurity=False).hexdigest()


def _verify_blob(raw, metadata):
    if (len(raw) != metadata["bytes"] or sha(raw) != metadata["sha256"]
            or _git_oid(raw) != metadata["oid"]):
        raise invalid("embedding_outpost_blob_mismatch", "An Outpost file does not match the reviewed pinned bytes.",
                      "Use an intact export or a trusted checkout containing the exact reviewed revision.", 409)


def _stage_unavailable():
    return invalid("embedding_outpost_not_staged", "The pinned Outpost documentation has not been staged in this lab.",
                   STAGE_COMMAND, 409)


def _stage_damaged():
    return invalid("embedding_outpost_stage_damaged", "The staged Outpost copy could not be verified.",
                   f"In the lab data folder, move embedding_corpora/staged/{DESTINATION} to a new backup location "
                   f"outside the lab data folder. Then rerun {STAGE_COMMAND} using the same lab data folder.", 409)


def _git_failure():
    return invalid("embedding_outpost_pin_unavailable", "The pinned Outpost Git objects could not be read locally.",
                   f"Use a trusted local checkout containing {PIN}. The staging command reads the existing local objects only.", 409)


@contextmanager
def _local_git(repo):
    """Use an empty control directory to avoid treating checkout configuration as input."""
    try:
        repo = Path(repo).expanduser().resolve(strict=True)
        with (Folder.registered(repo) as checkout, checkout.folder(".git") as gitdir,
              gitdir.folder("objects") as objects, objects.folder("info") as info):
            if info.lstat("alternates") is not None or not objects.path.is_dir():
                raise _git_failure()
            git = shutil.which("git", path=os.defpath)
            if git is None:
                raise _git_failure()
            with tempfile.TemporaryDirectory(prefix="modellab-outpost-git-") as work:
                control = Path(work)
                (control / "HEAD").write_text("ref: refs/heads/staging\n", encoding="ascii")
                (control / "refs").mkdir()
                (control / "objects").mkdir()
                env = {
                    "LANG": "C", "PATH": os.defpath,
                    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
                    "GIT_CONFIG_NOSYSTEM": "1", "GIT_NO_REPLACE_OBJECTS": "1",
                    "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1",
                    "GIT_ALLOW_PROTOCOL": "", "GIT_TERMINAL_PROMPT": "0",
                    "GIT_OBJECT_DIRECTORY": str(objects.path),
                }
                command = (git, "--no-replace-objects", f"--git-dir={control}",
                           "-c", f"core.hooksPath={os.devnull}", "-c", "protocol.allow=never")

                def run(args, limit):
                    return _read_git(command + tuple(args), env, limit)

                yield run
    except (OSError, ValueError, RuntimeError):
        raise _git_failure() from None


def _read_git(command, env, limit):
    """Read one bounded Git result, killing the local process on excess or timeout."""
    deadline = time.monotonic() + 10
    with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as child:
        try:
            data = bytearray()
            with selectors.DefaultSelector() as available:
                available.register(child.stdout, selectors.EVENT_READ)
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0 or not available.select(left):
                        raise _git_failure()
                    block = os.read(child.stdout.fileno(), min(65536, limit + 1 - len(data)))
                    if not block:
                        break
                    data.extend(block)
                    if len(data) > limit:
                        raise _git_failure()
            if child.wait(timeout=max(0, deadline - time.monotonic())) != 0:
                raise _git_failure()
            return bytes(data)
        except subprocess.TimeoutExpired:
            raise _git_failure() from None
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def _selected_blobs(run, policy):
    """Verify all exact tree names and sizes before opening any selected blob."""
    selected = [*policy["retained_files"], policy["source"]["licence"]]
    expected = {item["path"]: item for item in selected}
    listing = run(("ls-tree", "--full-tree", "-lz", PIN, "--", *expected), 8192)
    found = set()
    try:
        for entry in listing.rstrip(b"\0").split(b"\0"):
            description, path = entry.decode("ascii").split("\t", 1)
            mode, kind, oid, size = description.split()
            item = expected[path]
            if (mode not in ("100644", "100755") or kind != "blob" or path in found
                    or oid != item["oid"] or int(size) != item["bytes"] or int(size) > MAX_SOURCE_BYTES):
                raise ValueError()
            found.add(path)
        if found != expected.keys():
            raise ValueError()
    except (KeyError, ValueError):
        raise _git_failure() from None
    result = {}
    for item in selected:
        raw = run(("cat-file", "blob", item["oid"]), item["bytes"])
        _verify_blob(raw, item)
        result[item["path"]] = raw
    return result


def _write(folder, name, payload):
    with folder.open(name, "xb", permissions=0o600) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _read_staged(data_dir):
    raw_manifest, policy = _policy()
    try:
        with collection(data_dir) as owned, owned.folder("staged") as staged:
            if staged.lstat(DESTINATION) is None:
                raise _stage_unavailable()
            try:
                with staged.folder(DESTINATION) as snapshot, snapshot.folder("docs") as docs:
                    if read_bounded(snapshot, "selection.json", len(raw_manifest)) != raw_manifest:
                        raise ValueError("The staged selection differs from the compiled selection.")
                    notice = policy["source"]["licence"]
                    _verify_blob(read_bounded(snapshot, "LICENSE", notice["bytes"]), notice)
                    result = []
                    for item in policy["retained_files"]:
                        raw = read_bounded(docs, item["path"].removeprefix("docs/"), item["bytes"])
                        _verify_blob(raw, item)
                        result.append(source_record(NAMESPACE, item["family"], item["path"], utf8(raw),
                                                    PIN, "MIT", item["oid"]))
                    return tuple(result)
            except (LabError, OSError, ValueError):
                raise _stage_damaged() from None
    except FileNotFoundError:
        raise _stage_unavailable() from None


def stage_outpost(data_dir, repo):
    """Copy only the reviewed Git objects into a private, atomically published folder."""
    raw_manifest, policy = _policy()
    with _local_git(repo) as run:
        copied = _selected_blobs(run, policy)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    with collection(data_dir, create=True) as owned, _folder(owned, "staged", create=True) as staged:
        temp = f".stage-{uuid4().hex}"
        staged.mkdir(temp)
        try:
            with staged.folder(temp) as holding, _folder(holding, "docs", create=True) as docs:
                _write(holding, "selection.json", raw_manifest)
                _write(holding, "LICENSE", copied["LICENSE"])
                for name in (m["path"] for m in policy["retained_files"]):
                    _write(docs, name.removeprefix("docs/"), copied[name])
                docs.fsync()
                holding.fsync()
            try:
                staged.rename_exclusive(temp, staged, DESTINATION)
            except FileExistsError:
                _read_staged(data_dir)
            staged.fsync()
        finally:
            staged.remove_folder(temp)
    return {"staged": DESTINATION, "revision": PIN, "selection_sha256": POLICY_SHA,
            "copied_documents": len(copied) - 1,
            "document_bytes": sum(len(value) for name, value in copied.items() if name != "LICENSE"),
            "licence_bytes": len(copied["LICENSE"])}


def _section_key(item):
    return (item["path"], tuple(item["heading_path"]), item["occurrence"], item["heading_line"])


def _selected_sections(sources, extraction):
    """Return only exact direct bodies of selected headings, with original ranges."""
    _, policy = _policy()
    expected = {meta["path"]: meta for meta in policy["retained_files"]}
    supplied = {source.path: source for source in sources}
    if len(supplied) != len(sources) or supplied.keys() != expected.keys():
        raise invalid("embedding_outpost_policy", "The source paths do not match the reviewed Outpost selection.")
    families, all_sections = {}, {}
    for path, meta in expected.items():
        source = supplied[path]
        _verify_blob(source.text.encode("utf-8"), meta)
        if source != source_record(NAMESPACE, meta["family"], path, source.text, PIN, "MIT", meta["oid"]):
            raise invalid("embedding_outpost_policy", "An Outpost source does not match the pinned provenance.")
        family = families.setdefault(meta["family"], Family(id=meta["family"], split=meta["split"]))
        available = {
            (path, section.heading_path, section.occurrence, section.heading_line): section
            for section in sections(source)
        }
        for item in meta["selected_sections"]:
            key = _section_key({"path": path, **item})
            if key not in available:
                raise invalid("embedding_outpost_policy", "A reviewed heading is missing from the pinned source.")
            selected = available[key]
            chunks = tuple(extract_section(source, family, selected, extraction, omit_titles=True))
            all_sections[key] = (family, chunks)
    return families, all_sections


# Exact reviewed byte ranges in the named direct bodies. The terrain print
# paragraph begins at 3840, outside every permitted walking-range negative.
# A larger chunk that includes it has no grade-zero approval.
_NEGATIVE_CHUNKS = {
    ("docs/map-getting-around.md", 1): {((43, 293),)},
    ("docs/map-getting-around.md", 47): {
        ((2900, 3667),), ((2900, 3409),), ((3410, 3838),), ((2900, 3838),),
    },
    ("docs/epub.md", 60): {
        ((2854, 3021), (3023, 3258), (3260, 3343), (3345, 3444)),
        ((2854, 3021), (3023, 3258), (3260, 3343)),
    },
}

# These isolated tails and references do not support their heading on their
# own. They stay searchable as unjudged text when produced at these boundaries.
_POSITIVE_OMISSIONS = {
    ("docs/epub.md", 60): {((3345, 3444),)},  # A developer link.
    ("docs/household-papers.md", 139): {((8144, 8377),)},  # Database retention.
    ("docs/storage.md", 3): {((910, 954),)},  # A trailing sentence fragment.
    ("docs/storage.md", 19): {((1370, 1963),), ((1370, 1875),), ((1878, 1963),)},  # Changing/removing locations.
    ("docs/storage.md", 247): {((13360, 13928),), ((13360, 13845),), ((13846, 13928),)},  # Restoring.
    ("docs/updating.md", 8): {((917, 973),)},  # A command without the installation type.
    ("docs/tools-compass.md", 37): {((2618, 2746),)},  # The separate map centre card.
    ("docs/tools-solar-clock.md", 18): {((2300, 2405),)},  # Isolated marking-error assumptions.
    ("docs/tools-solar-clock.md", 49): {((3297, 3387),)},  # Printer paper sizes without the template.
    ("docs/messages.md", 40): {((2482, 2622),)},  # Server file storage.
}


def _contains_heading(text, heading):
    needle, haystack = words(heading), words(text)
    return bool(needle) and any(haystack[i:i + len(needle)] == needle
                                for i in range(len(haystack) - len(needle) + 1))


def _plan_weak_labels(policy, by_section, saved_passages):
    saved_ids = {p.id for p in saved_passages}
    unique_queries, plans = set(), []
    exclusions = Counter({key: 0 for key in (
        "weak_short_bodies", "weak_heading_phrase_bodies", "weak_unjudged_fragments",
        "weak_duplicate_queries", "weak_queries_without_support", "weak_train_queries_without_negative",
        "weak_negative_edges_without_grade", "weak_negative_candidates_omitted",
    )})
    approvals = policy["negative_review"]
    allowed_directions = {(p["query_family"], p["candidate_family"])
                          for p in approvals["approved_directional_family_pairs"]}
    directed = defaultdict(list)
    for edge in approvals["candidates"]:
        first, second = _section_key(edge["query_section"]), _section_key(edge["candidate_section"])
        pair = (edge["query_family"], edge["candidate_family"])
        if pair not in allowed_directions or (by_section[first][0].id, by_section[second][0].id) != pair:
            raise invalid("embedding_outpost_policy", "A reviewed negative edge has the wrong family.")
        directed[first].append((second, edge["review_basis"]))

    for key, (family, chunks) in sorted(by_section.items()):
        path, headings, _, line = key
        heading = headings[-1]
        label_text = normalise(heading)
        if label_text in unique_queries:
            exclusions["weak_duplicate_queries"] += 1
            continue
        positives = []
        for chunk in chunks:
            if chunk.id not in saved_ids:
                continue
            if len(chunk.text.encode("utf-8")) < 40:
                exclusions["weak_short_bodies"] += 1
            elif _contains_heading(chunk.text, heading):
                exclusions["weak_heading_phrase_bodies"] += 1
            elif chunk.ranges in _POSITIVE_OMISSIONS.get((path, line), ()):
                exclusions["weak_unjudged_fragments"] += 1
            else:
                positives.append(chunk)
        if not positives:
            exclusions["weak_queries_without_support"] += 1
            continue
        negatives = {}
        if family.split == "train":
            positive_matches = [(normalise(p.text), trigrams(p.text)) for p in positives]
            question_grams = trigrams(heading)
            for candidate, basis in directed[key]:
                other, options = by_section[candidate]
                candidate_path, _, _, candidate_line = candidate
                ranges = _NEGATIVE_CHUNKS.get((candidate_path, candidate_line), ())
                surviving = 0
                for option in options:
                    norm, grams = normalise(option.text), trigrams(option.text)
                    if (option.id not in saved_ids or other.split != "train" or other.id == family.id
                            or option.ranges not in ranges or _contains_heading(option.text, heading)
                            or near(grams, question_grams)
                            or any(norm == p_norm or near(grams, p_grams) for p_norm, p_grams in positive_matches)):
                        exclusions["weak_negative_candidates_omitted"] += 1
                        continue
                    negatives[option.id] = Evidence(kind="reviewed", label="Outpost directed chunk review v1", note=basis)
                    surviving += 1
                if not surviving:
                    exclusions["weak_negative_edges_without_grade"] += 1
            if not negatives:
                exclusions["weak_train_queries_without_negative"] += 1
                continue
        unique_queries.add(label_text)
        plans.append((f"weak-{Path(path).stem}-{line}", family, heading, positives, negatives))

    def make_labels(corpus_id, passages):
        queries, grades = [], []
        inventories = {split: inventory_passage_ids(passages, "split", split)
                       for split in ("train", "validation", "final")}
        for query_id, family, heading, positives, negatives in plans:
            labels = {**{p.id: (2, WEAK) for p in positives},
                      **{p: (0, evidence) for p, evidence in negatives.items()}}
            inventory = inventories[family.split]
            queries.append(Query(id=query_id, version=1, corpus_id=corpus_id, family_id=family.id,
                                 split=family.split, text=heading, inventory="split",
                                 inventory_sha256=inventory_digest(inventory),
                                 coverage="complete" if len(inventory) == len(labels) else "partial",
                                 answer_status="known_answer", answer_source=None,
                                 use="train_example" if family.split == "train" else "evaluation"))
            grades.extend(Judgement(query_id=query_id, query_version=1, passage_id=ident,
                                    grade=grade, source=evidence)
                          for ident, (grade, evidence) in labels.items())
        return queries, grades

    return exclusions, make_labels


def build_pinned_bundle(sources, extraction):
    """Recompute the exact approved extraction and development grades from copied bytes."""
    _, policy = _policy()
    families, by_section = _selected_sections(sources, extraction)
    chunks = [chunk for _, selected_chunks in by_section.values() for chunk in selected_chunks]
    if len(chunks) > MAX_PASSAGES:
        raise invalid("embedding_passage_limit", "The pinned selection exceeds the maximum passage count.")
    counts = policy["counts"]
    selection = SelectionPolicy(
        version=policy["selection_version"], review_version="outpost-docs-review-v1",
        weak_signal=policy["policy"]["weak_heading_version"], exclusions=tuple(
            Exclusion(reason=reason, count=count) for reason, count in (
                ("unlisted_markdown_files", counts["excluded_unlisted_markdown"]["files"]),
                ("candidate_files_excluded_by_review", counts["excluded_candidate_documents"]["files"]),
                ("headings_in_excluded_candidate_files", counts["excluded_candidate_documents"]["headings"]),
                ("unselected_headings_in_retained_files", counts["retained_documents"]["unselected_headings"]),
            )
        ),
    )
    settings = CorpusSettings(source_kind="outpost_docs", source_namespace=NAMESPACE,
                              source_revision=PIN, licence_notice=policy["source"]["licence"]["notice"],
                              extraction=extraction, selection_policy=selection)
    return freeze(settings, LABEL, False, families.values(), sources, chunks,
                  plan_labels=lambda saved: _plan_weak_labels(policy, by_section, saved))


def build_staged_bundle(data_dir, extraction):
    """Use only the local lab-owned stage; opening Git is a terminal-only action."""
    return build_pinned_bundle(_read_staged(data_dir), extraction)
