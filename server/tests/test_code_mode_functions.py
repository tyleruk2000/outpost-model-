"""Functions in the lab's interpreter: `def` with plain parameters, `return`, and calls to them.

What is accepted: a `def` at the top level of the program, with plain positional
parameters (no defaults, no `*`, no `**`, no annotations, no decorators), a body of the
subset's statements and `return` with or without a value. A function is called by name
with exactly its parameters, in order. Inside it, the names it assigns (and its
parameters) are its own and last for one call; any other name is read from the
program's top level when it runs, as Python does. Calls nest at most `call_depth` deep,
and the bodies of the calls under way at most `call_nesting` parse-tree levels in all;
every statement and expression inside a function counts against the step limit and
the wall clock like any other.

What is refused, with a plain message: a `def` anywhere but the top level (so no
closures over another call's names), a second `def` of one name, a function named as a
tool or built-in or given a value, a function used as a value, `return` outside a
function, and calls with the wrong number of values or with keywords.
"""

import sys
import time

import pytest

from modellab.agents.code_mode import interpreter
from modellab.agents.code_mode.interpreter import Limits, LimitReached, ProgramError, Refused

TOOLS = {"list_runs": [], "get_run": ["run_id"]}
RUNS = [{"id": "run-a", "loss": 2.31}, {"id": "run-b", "loss": 2.44}]


def run(source, *, log=None, limits=None, clock=time.monotonic):
    def call(name, arguments):
        if log is not None:
            log.append((name, arguments))
        if name == "list_runs":
            return [dict(r) for r in RUNS]
        return {"id": arguments["run_id"], "evaluations": [{"val_loss": 2.9}, {"val_loss": 2.5}]}
    return interpreter.run(source, TOOLS, call, limits or Limits(), clock=clock)


def printed(source, **options):
    return run(source, **options)["printed"]


# --- what runs --------------------------------------------------------------------------

@pytest.mark.parametrize("source, expected", [
    ("def double(x):\n    return x * 2\nprint(double(4))", "8\n"),
    ("def nothing():\n    pass\nprint(nothing())", "None\n"),
    ("def bare():\n    return\nprint(bare())", "None\n"),
    ("def add(a, b, c):\n    return a + b + c\nprint(add(1, 2, 3))", "6\n"),
    # return leaves a loop inside the function at once
    ("def first_big(xs):\n    for x in xs:\n        if x > 2:\n            return x\n    return None\n"
     "print(first_big([1, 5, 9]))", "5\n"),
    # a function calling another, and one calling itself
    ("def sq(x):\n    return x * x\ndef sum_sq(xs):\n    return sum([sq(x) for x in xs])\nprint(sum_sq([1, 2, 3]))",
     "14\n"),
    ("def fact(n):\n    if n <= 1:\n        return 1\n    return n * fact(n - 1)\nprint(fact(10))", "3628800\n"),
    # a docstring is a plain expression statement
    ('def f():\n    """Says hello."""\n    return "hello"\nprint(f())', "hello\n"),
    # lambda as key= inside a function sees the function's names
    ("def best(rows, field):\n    return min(rows, key=lambda r: r[field])\n"
     "print(best([{'v': 3}, {'v': 1}], 'v'))", "{'v': 1}\n"),
    # a function may be defined after the code that does not call it yet
    ("x = 1\ndef f():\n    return x\nprint(f())", "1\n"),
])
def test_functions_run_as_python_would(source, expected):
    assert printed(source) == expected


def test_a_function_calls_the_tools_and_returns_their_results():
    log = []
    source = ('def last_loss(run_id):\n    return get_run(run_id)["evaluations"][-1]["val_loss"]\n'
              'print([last_loss(r["id"]) for r in list_runs()])')
    assert printed(source, log=log) == "[2.5, 2.5]\n"
    assert [name for name, _ in log] == ["list_runs", "get_run", "get_run"]


def test_a_function_reads_a_top_level_tool_result_as_it_is_when_the_function_runs():
    # The nearest thing to a closure: a top-level name, read at call time, as in Python.
    source = ("def best():\n    return min(runs, key=lambda r: r['loss'])['id']\n"
              "runs = list_runs()\nprint(best())\nruns = runs[1:]\nprint(best())")
    assert printed(source) == "run-a\nrun-b\n"


def test_a_function_changing_a_top_level_list_changes_it_as_python_does():
    assert printed("seen = []\ndef note(x):\n    seen.append(x)\nnote(1)\nnote(2)\nprint(seen)") == "[1, 2]\n"


def test_a_functions_names_last_for_one_call_and_do_not_leak():
    with pytest.raises(ProgramError) as raised:
        run("def f():\n    inner = 1\n    return inner\nf()\nprint(inner)")
    assert "inner is used before it is given a value" in raised.value.message and raised.value.line == 5


def test_a_name_a_function_assigns_is_its_own_even_before_the_assignment():
    # Python's rule: assigning a name anywhere in a function makes it the function's own.
    with pytest.raises(ProgramError) as raised:
        run("total = 0\ndef add(x):\n    total += x\nadd(1)")
    assert "total is used before it is given a value" in raised.value.message and raised.value.line == 3
    assert printed("x = 'top'\ndef f():\n    x = 'own'\n    return x\nprint(f())\nprint(x)") == "own\ntop\n"


def test_a_function_cannot_see_the_names_of_the_function_that_called_it():
    with pytest.raises(ProgramError) as raised:
        run("def inner():\n    return secret\ndef outer():\n    secret = 1\n    return inner()\nouter()")
    assert "secret is used before it is given a value" in raised.value.message


def test_each_call_has_its_own_names_so_recursion_keeps_them_apart():
    source = ("def depth(n):\n    mine = n\n    if n > 0:\n        depth(n - 1)\n    return mine\nprint(depth(5))")
    assert printed(source) == "5\n"


def test_a_function_called_before_its_def_has_run_is_a_program_error():
    with pytest.raises(ProgramError) as raised:
        run("print(f())\ndef f():\n    return 1")
    assert raised.value.line == 1 and "f() is called before its def has run" in raised.value.message


def test_a_runtime_error_inside_a_function_names_the_line_inside_it():
    with pytest.raises(ProgramError) as raised:
        run("def f(d):\n    return d['missing']\nf({})")
    assert raised.value.line == 2


# --- what is refused --------------------------------------------------------------------

REFUSED = {
    # nested definitions: no closures over another call's names
    "def f():\n    def g():\n        pass": "def inside a block",
    "for i in range(2):\n    def f():\n        pass": "def inside a block",
    "if True:\n    def f():\n        pass": "def inside a block",
    # a name that is already something else
    "def list_runs():\n    return []": "def list_runs",
    "def get_run(run_id):\n    return get_run(run_id)": "def get_run",
    "def print(x):\n    pass": "def print",
    "def f():\n    pass\ndef f():\n    pass": "second def of f",
    "def f():\n    pass\nf = 1": "assignment to f",
    "def f():\n    pass\nfor f in range(2):\n    pass": "assignment to f",
    "def f(get_run):\n    pass": "assignment to get_run",
    "def f(len):\n    pass": "assignment to len",
    "def f():\n    pass\ndef g(f):\n    pass": "assignment to f",
    "def __f():\n    pass": "name __f",
    "def f(__x):\n    pass": "name __x",
    # a function as a value
    "def f():\n    pass\nx = f": "name f",
    "def f():\n    pass\nprint(f)": "name f",
    "def f(x):\n    return x\ny = sorted([1], key=f)": "key=",
    # parameters other than plain names
    "def f(x=1):\n    pass": "parameter default",
    "def f(*xs):\n    pass": "star *",
    "def f(**kw):\n    pass": "star **",
    "def f(*, x):\n    pass": "keyword-only parameter",
    "def f(x, /):\n    pass": "positional-only parameter",
    "def f(x: int):\n    pass": "annotation",
    "def f() -> int:\n    pass": "annotation",
    "@g\ndef f():\n    pass": "decorator",
    "def f[T](x):\n    pass": "type parameter",
    "async def f():\n    pass": "async def",
    # calls that do not fit the def
    "def f(a, b):\n    pass\nf(1)": "wrong number of values to f",
    "def f(a):\n    pass\nf(1, 2)": "wrong number of values to f",
    "def f(a):\n    pass\nf(a=1)": "argument a to f",
    # unpacking is refused as itself, not as a count of values that would be wrong
    "def f():\n    pass\nf(*[])": "star *",
    "def f(a):\n    pass\nf(**{'a': 1})": "star **",
    # return and the loop words in the wrong place
    "return 1": "return outside a function",
    "for i in range(2):\n    return i": "return outside a function",
    "def f():\n    break": "break outside a loop",
    # what stays out
    "def f():\n    import os": "import",
    "def f():\n    yield 1": "yield",
    "def f():\n    global x": "global",
    "def f():\n    x = 1\n    def g():\n        nonlocal x": "def inside a block",
}


@pytest.mark.parametrize("source, construct", REFUSED.items())
def test_what_falls_outside_functions_in_the_subset_is_refused_before_anything_runs(source, construct):
    log = []
    with pytest.raises(Refused) as raised:
        run(source, log=log)
    assert raised.value.construct == construct
    assert raised.value.message.startswith(f"line {raised.value.line}: ")
    assert "outside the lab's interpreter" in raised.value.message
    assert log == [] and raised.value.printed == ""


@pytest.mark.parametrize("source, words", [
    ("def f():\n    def g():\n        pass", "top level"),
    ("def get_run(run_id):\n    return 1", "a built-in or a tool"),
    ("def f():\n    pass\ndef f():\n    pass", "once"),
    ("def f():\n    pass\nx = f", "can only be called"),
    ("def f(x=1):\n    pass", "def best(runs):"),
    ("def f(a, b):\n    pass\nf(1)", "f takes 2 values: a, b"),
    ("def f(a, b):\n    pass\nf(1)", "giving `f` 1 value is"),
    ("def f():\n    pass\nf(1, 2)", "giving `f` 2 values is"),
    ("def f(a):\n    pass\nf(a=1)", "in order"),
    ("return 1", "inside a def"),
])
def test_a_refusal_about_functions_says_what_is_allowed_instead(source, words):
    with pytest.raises(Refused) as raised:
        run(source)
    assert words in raised.value.message


def test_import_is_still_refused_with_its_own_message():
    with pytest.raises(Refused) as raised:
        run("import json")
    assert raised.value.construct == "import"
    assert raised.value.message == ("line 1: `import` is outside the lab's interpreter. Nothing can be imported: "
                                    "the tools and the built-ins are already there.")


def test_the_subset_paragraph_names_def_and_return_and_no_longer_says_there_is_no_def():
    assert "def" in interpreter.SUBSET and "return" in interpreter.SUBSET
    assert "no def" not in interpreter.SUBSET and "import" in interpreter.SUBSET


# --- limits inside functions ------------------------------------------------------------

def test_unbounded_recursion_meets_the_call_depth_limit_quickly():
    started = time.monotonic()
    with pytest.raises(LimitReached) as raised:
        run("def f(n):\n    return f(n + 1)\nf(0)")
    assert raised.value.limit == "call_depth" and raised.value.line == 2
    assert "20" in raised.value.message
    assert time.monotonic() - started < 2


def test_mutual_recursion_meets_the_call_depth_limit():
    with pytest.raises(LimitReached) as raised:
        run("def a(n):\n    return b(n)\ndef b(n):\n    return a(n)\na(0)")
    assert raised.value.limit == "call_depth"


def test_calls_exactly_as_deep_as_the_limit_are_allowed():
    source = "def down(n):\n    if n == 0:\n        return 0\n    return down(n - 1)\nprint(down({}))"
    # The top-level call is depth 1, so down(19) makes 20 calls at once.
    assert printed(source.format(19)) == "0\n"
    with pytest.raises(LimitReached) as raised:
        run(source.format(20))
    assert raised.value.limit == "call_depth"
    assert printed(source.format(4), limits=Limits(call_depth=5)) == "0\n"


def _nest(opening, closing, times, inner="f(n + 1)"):
    return opening * times + inner + closing * times


# Functions whose bodies nest as deeply as the check allows, calling themselves. The walker
# recurses a few times per level (most per level for a tuple, which Python builds through a
# generator: three frames a level), so the limits on calls must end each before Python's own
# recursion limit of 1,000 frames. The deepest found (the last below: a body of 36 tuples, so
# that five calls fill the 200 levels exactly, called from 44 tuples at the top level) took
# 708 frames of Python's stack below `run`, measured on 26 December 2026 under Python 3.13
# and 3.15 alike; frames are counted the same on Linux and macOS.
DEEP = [
    f"def f(n):\n    return {_nest('(', ' + 1)', 43)}\nf(0)",
    f"def f(n):\n    return {_nest('(', ',)', 43)}\nf(0)",
    "def f(n):\n    return " + "sorted([1], key=lambda r: " * 14 + "f(n + 1)" + ")" * 14 + "\nf(0)",
    "def f(n):\n" + "".join("    " * (i + 1) + "if n >= 0:\n" for i in range(40)) + "    " * 41 + "f(n + 1)\nf(0)",
    # the same, called from the deepest the top level allows
    f"def f(n):\n    return {_nest('(', ',)', 43)}\nx = {_nest('(', ',)', 44, 'f(0)')}",
    f"def f(n):\n    return {_nest('(', ',)', 36, 'f(n)')}\nx = {_nest('(', ',)', 44, 'f(0)')}",
]

# The child process calls `run` three frames from the bottom of its stack, and a tool call
# made from the deepest point adds its own few; 950 frames leaves room for both under
# Python's limit of 1,000, so a program that would exhaust the child's stack fails here first.
CHILD_FRAMES_FOR_RUN = 950


def _stack_depth():
    frame, depth = sys._getframe(), 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    return depth


@pytest.mark.parametrize("source", DEEP)
def test_the_deepest_programs_allowed_end_at_a_limit_and_never_exhaust_pythons_stack(source):
    before = sys.getrecursionlimit()
    # Python counts the frames below this test too, so the budget is the child's, whatever pytest uses.
    sys.setrecursionlimit(_stack_depth() + CHILD_FRAMES_FOR_RUN)
    try:
        with pytest.raises(LimitReached) as raised:
            run(source)
    finally:
        sys.setrecursionlimit(before)
    assert raised.value.limit == "call_nesting"
    assert raised.value.message.endswith("more than 200 levels deep in all")


def test_small_functions_meet_the_call_depth_limit_before_the_nesting_limit():
    with pytest.raises(LimitReached) as raised:
        run("def f(n):\n    if n >= 0:\n        return f(n + 1)\nf(0)")
    assert raised.value.limit == "call_depth"


def test_work_inside_functions_counts_against_the_step_limit():
    with pytest.raises(LimitReached) as raised:
        run("def spin():\n    for i in range(10 ** 9):\n        pass\nspin()")
    assert raised.value.limit == "steps" and raised.value.line in (2, 3)
    # A tree of calls inside the depth limit still meets the step limit.
    with pytest.raises(LimitReached) as raised:
        run("def t(n):\n    if n == 0:\n        return 1\n    return t(n - 1) + t(n - 1)\nt(19)")
    assert raised.value.limit == "steps"


def test_steps_inside_a_function_are_counted_like_any_others():
    inside = run("def f():\n    x = 1\n    return x\nf()")["steps"]
    assert inside > run("x = 1")["steps"]
    with pytest.raises(LimitReached):
        run("def f():\n    x = 1\n    return x\nf()", limits=Limits(steps=inside - 1))


def test_the_wall_clock_is_checked_inside_functions():
    now = [0.0]

    def clock():
        now[0] += 0.01
        return now[0]

    with pytest.raises(LimitReached) as raised:
        run("def spin():\n    for i in range(19000):\n        pass\nspin()", clock=clock)
    assert raised.value.limit == "wall"


def test_tool_calls_made_inside_functions_count_against_their_limit():
    log = []
    with pytest.raises(LimitReached) as raised:
        run("def g():\n    list_runs()\nfor i in range(30):\n    g()", log=log)
    assert raised.value.limit == "tool_calls" and len(log) == 20


def test_values_made_inside_recursion_count_against_the_limits():
    with pytest.raises(LimitReached) as raised:
        run("def f(acc):\n    return f(acc + [0] * 999)\nf([])")
    assert raised.value.limit in ("list_size", "call_depth")
    with pytest.raises(LimitReached) as raised:
        run("def f(n):\n    x = [[0] * 999 for i in range(999)]\n    if n:\n        f(n - 1)\nf(15)")
    assert raised.value.limit in ("values_made", "steps")


def test_the_call_limits_have_defaults_and_words():
    assert (Limits().call_depth, Limits().call_nesting) == (20, 200)
    assert {"call_depth", "call_nesting"} <= interpreter.LIMIT_NAMES
    assert interpreter.limit_message("call_depth", Limits()) == (
        "Functions were called more than 20 deep, one inside another")


# --- a program that only defines functions (lab-559) ------------------------------------
# The rule: every statement at the program's top level is a `def` (or `pass`, or a bare
# constant such as a docstring), and there is at least one `def`, so nothing could run. Such a program is not run; it ends
# `NotCalled`, before anything runs, and the model is told, as it is told of a refusal.
# A program whose top level does anything else (calls one of its functions, calls a tool,
# assigns a name) runs as before, and so does one that prints nothing.

@pytest.mark.parametrize("source, names, words", [
    ('def main():\n    e = get_run("run-b")["evaluations"]\n    print(round(e[0]["val_loss"] - e[-1]["val_loss"]))',
     ["main"], "defines `main()` but never calls it"),
    ("def best(runs):\n    return min(runs)", ["best"], "defines `best(...)` but never calls it"),
    ("def a():\n    pass\ndef b():\n    return 1", ["a", "b"], "defines `a()` and `b()` but calls neither of them"),
    ("def a():\n    pass\ndef b():\n    pass\ndef c(x):\n    pass", ["a", "b", "c"],
     "defines `a()`, `b()` and `c(...)` but calls none of them"),
    ('"""Find the loss."""\ndef main():\n    pass\npass\n0', ["main"], "defines `main()` but never calls it"),
])
def test_a_program_that_only_defines_functions_runs_nothing_and_says_so(source, names, words):
    log = []
    with pytest.raises(interpreter.NotCalled) as raised:
        run(source, log=log)
    ending = raised.value
    assert ending.functions == names and words in ending.message
    assert "so nothing ran and nothing was printed" in ending.message
    assert "at the top level, outside any function" in ending.message
    assert log == [] and (ending.printed, ending.steps, ending.calls) == ("", 0, 0)
    assert not isinstance(ending, Refused)


def test_the_message_says_which_function_to_call_when_there_is_one():
    with pytest.raises(interpreter.NotCalled) as raised:
        run("def main():\n    print(1)")
    assert raised.value.message == (
        "the program defines `main()` but never calls it, so nothing ran and nothing was printed. Call `main()` "
        "at the top level, or write its statements at the top level, outside any function.")


def test_the_message_names_at_most_five_functions_however_many_are_defined():
    names = [f"f{i}" for i in range(12)]
    with pytest.raises(interpreter.NotCalled) as raised:
        run("".join(f"def {name}():\n    pass\n" for name in names))
    assert raised.value.functions == names
    assert raised.value.message == (
        "the program defines 12 functions (`f0()`, `f1()`, `f2()`, `f3()`, `f4()` and 7 more) but calls none of "
        "them, so nothing ran and nothing was printed. Call the one that does the work at the top level, or write "
        "the statements at the top level, outside any function.")


@pytest.mark.parametrize("source, expected_calls", [
    # It calls one of its functions, which prints nothing: it ran, so it is done, as before.
    ('def main():\n    e = get_run("run-b")\nmain()', 1),
    # Top-level statements that do work but print nothing: done, as before.
    ('e = get_run("run-b")["evaluations"]\nd = e[0]["val_loss"] - e[-1]["val_loss"]', 1),
    # Functions defined, none called, but the top level did work of its own: done, as before.
    ('def show(x):\n    print(x)\nruns = list_runs()', 1),
    ("x = 1", 0),
])
def test_a_program_with_anything_else_at_its_top_level_runs_as_before(source, expected_calls):
    log = []
    result = run(source, log=log)
    assert result["printed"] == "" and len(log) == expected_calls == result["calls"]


def test_a_refusal_in_a_program_of_functions_alone_is_still_a_refusal():
    with pytest.raises(Refused) as raised:
        run("def get_run(run_id):\n    return 1")
    assert "a built-in or a tool" in raised.value.message
    with pytest.raises(Refused):
        run("def main():\n    import os")
