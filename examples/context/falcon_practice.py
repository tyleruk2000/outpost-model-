#!/usr/bin/env python3
"""Print the small authored texts used for the real Chat and Knowledge examples."""

import argparse

PASSAGE = "Falcon uses three servers. Its coordinator is Mira. The handbook is stored in "
NOTES = PASSAGE + "the local archive.\n" + "The key is stored in the safe. A warning lamp marks the entrance. " * 4
QUESTION = "How many servers does Falcon use?"
FOLLOWUP = "How many servers does it use?"
EARLIER = "Use the Falcon note for the next question. " + ("This is another practice sentence. " * 20).rstrip()
INPUT = f"Use references if present. Say when unknown. Cite [n].\n[1] {PASSAGE}\nQ: {QUESTION}\nA:"
ANSWER = " Falcon uses three servers [1].\n"
TRAINING = (INPUT + ANSWER) * 60 + ANSWER * 180 + f"\n{EARLIER} {FOLLOWUP}\nYou: Model:\nabcdefghijklmnopqrstuvwxyz\n"
MATERIALS = {"notes": NOTES, "training": TRAINING, "earlier-message": EARLIER}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=MATERIALS)
    print(MATERIALS[parser.parse_args().material], end="")
