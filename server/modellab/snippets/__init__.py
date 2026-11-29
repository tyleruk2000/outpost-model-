"""Snippets: every number a panel shows, as a few lines of Python to run, read and change.

Each panel has a "Reproduce this in Python" link. It asks `POST /api/snippets/{name}`
for a short program, with the panel's own run, step, prompt and settings filled in,
that prints the same numbers the panel shows. The program uses only `modellab.lab`
(the lab's public way into a trained model), `torch`, `math` and the model's own
modules, so a learner who copies it has the whole computation in front of them and
can change it: another token, another head, a part switched off.

`templates.py` writes the programs; `routes.py` checks every value of a request before
a template sees it. A value goes into the program only as a Python literal made from a
checked int, float, list of ints or known word, or as `repr()` of a string: nothing from
a request is ever written into the code as code.
"""
