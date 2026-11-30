"""The original field-station teaching lesson and its exhaustive authored grades."""

from functools import lru_cache
from pathlib import Path

from .corpus import (
    CorpusSettings, Evidence, Extraction, Family, Judgement, Query, SelectionPolicy,
    extract_section, freeze, inventory_digest, sections, source_record,
)

NAMESPACE = "modellab-field-station"
REVISION = "authored-1"
LABEL = "Field-station example"
AUTHOR = Evidence(kind="authored_teaching", label="Model lab field-station lesson v1")
# Each entry becomes its own original Markdown source under the given split and family.
DOCUMENTS = (
    ("train", "brine-pump", "primer", "Prime the brine pump", "BRINE-410: Close the drain, pour 200 ml of clean brine into the priming cup, then turn the handle twice before switching on."),
    ("train", "brine-pump", "checklist", "Before switching on", "Before powering BRINE-410, shut the drain and add 200 ml of clean brine. Give the handle two turns by hand."),
    ("train", "brine-pump", "rinse", "Rinse the sample tray", "BRINE-401 rinses the sample tray. Leave its drain open and rinse the lid with plain water."),
    ("train", "river-radio", "reset", "Replay observations", "RIVER-208 stores unsent observations. After reconnecting, hold Send for three seconds to replay those kept readings."),
    ("train", "river-radio", "queue", "Read the queue counter", "On a RIVER-208 panel, the square counter shows observations still waiting to be sent."),
    ("train", "roof-vent", "frost", "Close the vent during frost", "After the blue frost marker appears, close VENT-071 to the first latch and leave the lower grille open."),
    ("train", "roof-vent", "hinge", "Fit a hinge", "The second latch on VENT-071 is for access when fitting a hinge. Its lower grille has a separate catch."),
    ("validation", "lens-board", "noon", "Align the dial", "LENS-503 uses a short noon shadow to align its dial. Turn the wide mark until it meets the tip of the shadow."),
    ("validation", "lens-board", "shade", "Remove and store the cover", "Record LENS-503 readings after you remove the shade cover. Store that cover under the board."),
    ("validation", "chart-drawer", "sleeve", "Put away damp chart slips", "Place damp CHART-116 slips in the loose sleeve before you close the shallow drawer."),
    ("validation", "chart-drawer", "dry", "Dry a chart", "CHART-116 paper dries in the open rack. Move it to the labelled drawer the next morning."),
    ("final", "deck-tally", "register", "Write the wet arrivals register", "Enter DECK-302 arrivals in the green register. Mark the line with a circle if the deck was wet."),
    ("final", "deck-tally", "counter", "Transfer morning arrivals", "The DECK-302 handheld counter measures morning arrivals. Its transfer sheet uses circles beside wet entries."),
    ("final", "filter-shelf", "rack", "Place new and used pads", "FILTER-806 replacement pads wait on the upper shelf. Put used pads in the checked tray beside its lower rail."),
    ("final", "filter-shelf", "stock", "Read the stock label", "The FILTER-806 pad label shows stock and a shelf letter. Lower-rail trays have red labels."),
)
QUESTIONS = (
    ("prime-brine-pump", "brine-pump", "How do I fill and prime the brine pump before powering it?", {"primer": 3, "checklist": 3, "rinse": 1}),
    ("replay-observations", "river-radio", "How does the field radio replay stored observations?", {"reset": 3, "queue": 1}),
    ("latch-roof-vent", "roof-vent", "How should the roof vent be latched when frost appears?", {"frost": 3, "hinge": 1}),
    ("align-noon-shadow", "lens-board", "Where should the noon shadow meet the dial mark?", {"noon": 3, "shade": 1}),
    ("stow-damp-slips", "chart-drawer", "Where do I put damp chart slips before shutting the drawer?", {"sleeve": 3, "dry": 1}),
    ("mark-wet-arrivals", "deck-tally", "How do I mark arrivals when the deck was wet?", {"register": 3, "counter": 2}),
    ("place-filter-pads", "filter-shelf", "Where do new and used filter pads go?", {"rack": 3, "stock": 2}),
    ("chart-jam-warning", "chart-drawer", "What colour lamp warns about a jam in CHART-116?", {}),
)


@lru_cache(maxsize=1)
def authored_bundle():
    """Build the public teaching example with every query–passage grade stated."""
    notice = Path(__file__).with_name("authored-mit.txt").read_bytes().decode("utf-8")
    settings = CorpusSettings(source_kind="authored", source_namespace=NAMESPACE, source_revision=REVISION,
                              licence_notice=notice, extraction=Extraction(),
                              selection_policy=SelectionPolicy(version="field-station-v1", review_version=None,
                                                               weak_signal=None, exclusions=()))
    families, sources, source_slugs, passages = {}, [], {}, []
    for split, family_id, slug, title, text in DOCUMENTS:
        family = families.setdefault(family_id, Family(id=family_id, split=split))
        source = source_record(NAMESPACE, family_id, f"{split}/{family_id}/{slug}.md",
                               f"# {title}\n\n{text}\n", REVISION, "MIT")
        sources.append(source)
        source_slugs[source.id] = slug
        for section in sections(source):
            passages.extend(extract_section(source, family, section, settings.extraction))

    def grade(corpus_id, saved_passages):
        queries, judgements = [], []
        inventory = inventory_digest(p.id for p in saved_passages)
        for query_id, family_id, question, nonzero in QUESTIONS:
            split = families[family_id].split
            queries.append(Query(id=query_id, version=1, corpus_id=corpus_id, family_id=family_id, split=split,
                                 text=question, inventory="all", inventory_sha256=inventory,
                                 coverage="complete", answer_status="known_answer" if nonzero else "declared_no_answer",
                                 answer_source=None if nonzero else AUTHOR,
                                 use="train_example" if split == "train" else "evaluation"))
            judgements.extend(Judgement(query_id=query_id, query_version=1, passage_id=p.id,
                                        grade=nonzero.get(source_slugs[p.source_id], 0), source=AUTHOR)
                              for p in saved_passages)
        return queries, judgements

    return freeze(settings, LABEL, False, families.values(), sources, passages, plan_labels=lambda _: ({}, grade))
