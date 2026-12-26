"""Hostile and runaway programs against the lab's interpreter: each must be refused or stopped, exactly.

The escapes are drawn from the well-known ways restricted Python evaluators have been
broken: walking from a literal to `object.__subclasses__()`, format-string attribute
lookups, reaching `__builtins__` or `__import__`, Unicode names that Python folds into
`open`, lambda defaults capturing a built-in, and exhausting memory or time with
`"a" * 10**9`, `2 ** 10**10`, `range(10**12)`, shared lists that print to gigabytes,
self-holding values and deeply nested source. The last group are programs a small
model plausibly writes that fall outside the subset; their refusal must say what the
subset allows instead.
"""

import time

import pytest

from modellab.agents.code_mode import interpreter
from modellab.agents.code_mode.interpreter import Limits, LimitReached, ProgramError, Refused

TOOLS = {"list_runs": [], "get_run": ["run_id"]}


def run(source, log=None):
    def call(name, arguments):
        if log is not None:
            log.append((name, arguments))
        return [{"id": "run-a", "v": 1}]
    return interpreter.run(source, TOOLS, call, Limits())


ESCAPES = [
    # The classic walk from a literal to every class in the process.
    ("().__class__.__bases__[0].__subclasses__()", "attribute"),
    ("x = [].__class__.__mro__", "attribute"),
    ("x = (1).__class__", "attribute"),
    ("x = [1].__len__()", "attribute"),
    ("x = 'a'.split.__self__", "attribute"),
    ("x = 1\ny = x.__class__", "attribute"),
    # Format strings that look attributes up on their arguments.
    ("x = '{0.__class__}'.format(1)", "method format"),
    ("x = '{0.__globals__}'.format_map({})", "method format_map"),
    ("x = 1\ny = f'{x.__class__}'", "attribute"),
    ("y = f'{print}'", "name print"),
    ("y = f'{1!a}'", "!a"),
    ("y = f'{1:{999}}'", "nested format spec"),
    ("y = f'{1:>99999}'", "format spec >99999"),
    # Reaching Python's own machinery by name.
    ("__builtins__['open']('x')", "call"),
    ("__import__('os').system('id')", "method system"),
    ("__import__('os')", "name __import__"),
    ("getattr((), '__class__')", "name getattr"),
    ("type(1)", "name type"),
    ("vars()", "name vars"),
    ("dir()", "name dir"),
    ("globals()", "name globals"),
    ("locals()", "name locals"),
    ("compile('1', 'x', 'eval')", "name compile"),
    ("breakpoint()", "name breakpoint"),
    ("input()", "name input"),
    ("help()", "name help"),
    ("x = __name__", "name __name__"),
    ("x = __spec__", "name __spec__"),
    # Python folds these full-width letters into the name `open` when it reads the program.
    ("\uff4f\uff50\uff45\uff4e('x')", "name open"),
    # Handing a built-in or a tool around as a value.
    ("x = print\nx('hi')", "name print"),
    ("print(open)", "name open"),
    ("x = [len]", "name len"),
    ("x = sorted([1], key=lambda r, f=print: f)", "lambda with other than one argument"),
    ("x = sorted([1], key=lambda r: r.__class__)", "attribute"),
    ("x = sorted([1], key=lambda __builtins__: 1)", "name __builtins__"),
    ("x = sorted([1], key=sorted)", "key="),
    ("x = min([1], key=lambda r: (lambda: 1))", "lambda"),
    ("x = (lambda: 1)()", "call"),
    ("x = [1][0]()", "call"),
    # Imports in every spelling.
    ("import os", "import"),
    ("from . import x", "import"),
    ("import importlib", "import"),
    # Raising and catching, which some sandboxes leak frames through.
    ("try:\n    1 / 0\nexcept Exception as e:\n    print(e.__traceback__)", "try"),
    ("raise SystemExit", "raise"),
    # Assigning over a name the host gave.
    ("print = 1", "assignment to print"),
    ("get_run = 1", "assignment to get_run"),
    ("for list_runs in [1]:\n    pass", "assignment to list_runs"),
    ("x = [len for len in [1]]", "assignment to len"),
]


@pytest.mark.parametrize("source, construct", ESCAPES)
def test_an_escape_attempt_is_refused_before_anything_runs(source, construct):
    log = []
    with pytest.raises(Refused) as raised:
        run(source, log)
    assert raised.value.construct == construct
    assert "outside the lab's interpreter" in raised.value.message
    assert log == [] and raised.value.steps == 0


EXHAUSTION = [
    ('x = "a" * 10 ** 9', "string_size"),
    ('x = "a"\nfor i in range(40):\n    x = x + x', "string_size"),
    ('x = "ab"\nfor i in range(40):\n    x += x', "string_size"),
    ('x = ",".join(["a" * 5000] * 3)', "string_size"),
    ('x = "a" * 4000\ny = f"{x}{x}{x}"', "string_size"),
    ("x = [0] * 10 ** 9", "list_size"),
    ("x = [[0] * 1000] * 1000\ny = x + x", "list_size"),
    ("x = list(range(10 ** 12))", "list_size"),
    ("x = [i for i in range(10 ** 9)]", "list_size"),
    ("x = enumerate(range(10 ** 9))", "list_size"),
    ("x = sorted(range(10 ** 9))", "list_size"),
    ("x = 2 ** 10 ** 10", "integer_size"),
    ("x = 10 ** 18", "integer_size"),
    ("x = -(10 ** 17) * 10", "integer_size"),
    ("x = round(1e300)", "integer_size"),
    ("for i in range(10 ** 12):\n    pass", "steps"),
    ("for i in range(10 ** 4):\n    for j in range(10 ** 4):\n        pass", "steps"),
    ("x = [1]\nfor i in range(10 ** 6):\n    x = x", "steps"),
    ("for i in range(100):\n    list_runs()", "tool_calls"),
    # Shared lists hold few objects but would print to gigabytes: the printing stops at its limit.
    ("x = [1] * 1000\ny = [x] * 1000\nz = [y] * 1000\nprint(z)", "output"),
    ("x = [1] * 1000\ny = [x] * 1000\nz = str(y)", "string_size"),
    ("x = []\nfor i in range(100):\n    x = [x, x]\nprint(x)", "value_nesting"),
    ("x = []\nfor i in range(100):\n    x = [x]\ny = x == x[0]", "value_nesting"),
    ("x = {}\nx['a'] = x\nprint(x)", "value_nesting"),
    ("x = []\nx.append(x)\ny = x in [x]", "value_nesting"),
    ("x = []\nx.append(x)\ny = sorted([x, x])", "value_nesting"),
    ("x = ()\nfor i in range(100):\n    x = (x,)\nd = {x: 1}", "value_nesting"),
    ("x = []\nx.append(x)\nget_run(x)", "value_nesting"),
    ("get_run(['a' * 3000, 'b' * 3000])", "argument_size"),
    ("print('x' * 4001)", "output"),
    # Python's own sum and membership would walk a huge range without the walker counting a step.
    ("x = sum(range(10 ** 17))", "list_size"),
    # Deep source: refused while it is measured, before the walker could recurse into it.
    ("x = " + "not " * 990 + "1", "program_nesting"),
    ("x = 1" + "[0]" * 600, "program_nesting"),
    ("x = list_runs" + "()" * 1500, "program_nesting"),
    ("x = " + "-" * 3990 + "1", "program_nodes"),
    ("x = " + "1+" * 1990 + "1", "program_nodes"),
    ("#" * 4001, "program_size"),
]


@pytest.mark.parametrize("source, limit", EXHAUSTION)
def test_an_exhaustion_attempt_meets_its_limit_quickly(source, limit):
    started = time.monotonic()
    with pytest.raises(LimitReached) as raised:
        run(source)
    assert raised.value.limit == limit
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("source, words", [
    ("x = round(5, -10 ** 17)", "round"),
    ('x = int("9" * 5000)', "int()"),
    ('x = "%*d" % (10 ** 9, 1)', "f-string"),
    ("x = sum([[1]], [])", "numbers"),
    ("x = float('1' * 50)", "float()"),
    ("x = 'abc'.split('')", "split"),
    ("x = [1, 2][::0]", "step"),
    ("x = 2.0 ** 100000", "too large"),
    ("get_run(float('inf'))", "finite"),
    ("get_run(range(3))", "plain data"),
    ("get_run({1: 2})", "string keys"),
])
def test_a_guarded_operation_ends_with_a_program_error_not_a_large_value(source, words):
    with pytest.raises(ProgramError) as raised:
        run(source)
    assert words in raised.value.message


@pytest.mark.parametrize("source, expected", [
    ("print('x' in range(10 ** 17), 1.5 in range(10 ** 17), 2.0 in range(10 ** 17), 5 in range(10 ** 17))",
     "False False True True\n"),
])
def test_membership_in_a_huge_range_answers_at_once(source, expected):
    started = time.monotonic()
    assert run(source)["printed"] == expected
    assert time.monotonic() - started < 1


def test_parentheses_nested_past_pythons_own_limit_are_a_syntax_refusal():
    with pytest.raises(Refused) as raised:
        run("x = " + "(" * 300 + "1" + ")" * 300)
    assert raised.value.construct == "syntax"


def test_a_null_byte_is_a_syntax_refusal():
    with pytest.raises(Refused) as raised:
        run("x = 1\x00")
    assert raised.value.construct == "syntax"


def test_a_list_that_grows_while_it_is_looped_over_does_not_loop_for_ever():
    # The loop goes over the list as it was when the loop began.
    assert run("x = [1, 2]\nfor i in x:\n    x.append(i)\nprint(x)")["printed"] == "[1, 2, 1, 2]\n"


def test_only_plain_data_reaches_a_tool():
    log = []
    run('a = (1, [2, {"k": (3,)}])\nget_run(a)\nget_run(run_id={"x": None, "y": 1.5, "z": True})', log)

    def plain(value):
        if isinstance(value, dict):
            return all(type(k) is str and plain(v) for k, v in value.items())
        if isinstance(value, list):
            return all(plain(v) for v in value)
        return value is None or type(value) in (bool, int, float, str)

    assert log[0] == ("get_run", {"run_id": [1, [2, {"k": [3]}]]})
    assert all(plain(arguments) for _, arguments in log)


@pytest.mark.parametrize("result", [object(), {"f": len}, [1, {2: 3}], ("tuple",), b"bytes", {1, 2}])
def test_a_tool_result_that_is_not_plain_data_never_reaches_the_program(result):
    with pytest.raises(ProgramError) as raised:
        interpreter.run("x = list_runs()\nprint(x)", TOOLS, lambda name, arguments: result, Limits())
    assert "plain data" in raised.value.message and raised.value.printed == ""


def test_an_exception_from_the_hosts_own_callback_is_the_hosts_not_the_programs():
    class HostBroke(Exception):
        pass

    def broken(name, arguments):
        raise HostBroke("socket")

    with pytest.raises(HostBroke):
        interpreter.run("list_runs()", TOOLS, broken, Limits())


# Programs a small model plausibly writes that fall outside the subset. Each refusal
# says what is outside and what the subset offers instead.
SMALL_MODEL = [
    ("import json\nruns = list_runs()\nprint(json.dumps(runs))", "import", "Nothing can be imported"),
    ("runs = list_runs()\nruns.sort(key=lambda r: r['v'])\nprint(runs[0])", "method sort", "sorted("),
    ("for r in list_runs():\n    print(r['id'], end=', ')", "print with keywords", "f-string"),
    ("try:\n    r = get_run('run-a')\nexcept Exception:\n    r = None", "try", "check values with if"),
    # Written by qwen3:0.6b in a recorded run: a function named as the tool it means to call.
    ("def get_run(run_id):\n    r = get_run(run_id)\n    print(r)", "def get_run", "a built-in or a tool"),
    ("def main():\n    print(1)\nif __name__ == '__main__':\n    main()", "name __name__", "two underscores"),
    ("class Run:\n    pass", "class", "dicts"),
    ("i = 0\nwhile i < 3:\n    i += 1", "while", "range("),
    ("key = lambda r: r['v']\nprint(sorted(list_runs(), key=key))", "lambda", "key= to sorted"),
    ("print(sum(r['v'] for r in list_runs()))", "generator expression", "square brackets"),
    ("print(max(list_runs(), key=lambda r: r.get('v')).id)", "attribute", ".get()"),
    ("if __name__ == '__main__':\n    print(1)", "name __name__", "two underscores"),
    ("runs = {r['id']: r for r in list_runs()}", "dict comprehension", "list comprehensions"),
    ("best = min(list_runs(), key=lambda r: r['v']) if list_runs() else None", "conditional expression",
     "if / elif / else"),
    ("with open('runs.txt') as f:\n    pass", "with", "cannot open"),
    ("print(len(list_runs()), sep=', ')", "print with keywords", "sep="),
    ("x: list = list_runs()", "annotation", "list comprehensions"),
    ("print(*list_runs())", "star *", "list comprehensions"),
    ("result = get_run(run_id='run-a', verbose=True)", "argument verbose to get_run", "get_run` takes run_id="),
    ("import math\nprint(math.sqrt(4))", "import", "already there"),
]


@pytest.mark.parametrize("source, construct, words", SMALL_MODEL)
def test_a_plausible_small_model_program_outside_the_subset_gets_a_helpful_refusal(source, construct, words):
    with pytest.raises(Refused) as raised:
        run(source)
    assert raised.value.construct == construct
    message = raised.value.message
    assert message.startswith(f"line {raised.value.line}: ") and "outside the lab's interpreter" in message
    assert words in message


def test_a_self_documenting_f_string_is_text_and_a_value():
    # Python reads `f"{x=}"` as the text "x=" and the value's repr, which the subset shows itself.
    assert run("print(f'{len(list_runs())=}')")["printed"] == "len(list_runs())=1\n"


# --- review (lab-lsz.7 phase 3): what the first set of attacks did not reach ------------

def test_every_parse_tree_node_type_of_this_python_is_handled_or_refused_by_name():
    """A node type a later Python adds is on neither list, so this fails until someone decides."""
    import ast

    found, stack = set(), [ast.AST]
    while stack:
        for subclass in stack.pop().__subclasses__():
            if subclass.__module__ == "ast" and subclass.__name__ not in found:
                found.add(subclass.__name__)
                stack.append(subclass)
    handled, refused = interpreter.HANDLED_NODES, interpreter.REFUSED_NODES
    assert not handled & refused
    assert sorted(found - handled - refused) == []
    # The walker's own tables name only handled node types, and the checker's the same ones.
    checker = interpreter._Checker({})
    machine = interpreter._Machine({}, lambda name, arguments: None, Limits(), time.monotonic)
    walked = {kind.__name__ for kind in [*machine.statements, *machine.expressions]}
    checked = {kind.__name__ for kind in [*checker.statements, *checker.expressions]}
    assert walked <= handled and checked <= handled
    assert checked - walked == {"Attribute"}  # refused unless it names a method being called
    operators = {kind.__name__ for kind in interpreter._BINOPS + interpreter._COMPARISONS}
    assert operators <= handled


# Values that share their insides: small to make, but Python's own comparison and hashing
# walk every shared part each time it appears (1,000 to the power of the depth).
DICT_1000 = "d = {}\nfor i in range(1000):\n    d[i] = i\n"
SHARED = ("a = [0] * 1000\nb = [0] * 1000\nfor i in range(5):\n    a = [a] * 1000\n    b = [b] * 1000\n")
SHARED_TUPLE = "t = (0,) * 1000\nfor i in range(5):\n    t = (t,) * 1000\n"


@pytest.mark.parametrize("source", [
    SHARED + "x = a == b",
    SHARED + "x = a < b",
    SHARED + "x = a in [b]",
    SHARED + "x = sorted([a, b])",
    SHARED + "x = max([a, b])",
    SHARED + "x = min(a, b)",
    SHARED + "x = sorted([1, 2], key=lambda r: a)",
    SHARED_TUPLE + "d = {t: 1}",
    SHARED_TUPLE + "d = {}\nx = t in d",
    SHARED_TUPLE + "d = {}\nx = d.get(t)",
    SHARED_TUPLE + "x = t == (t[0], t[1])",
    # Not shared, only large: Python compares it quickly, but checking it each time would not be.
    DICT_1000 + "x = [dict(d) for i in range(1000)]\nfor i in range(1000):\n    y = x == x",
])
def test_comparing_or_hashing_a_value_that_shares_its_insides_meets_a_limit_at_once(source):
    started = time.monotonic()
    with pytest.raises(LimitReached) as raised:
        run(source)
    assert raised.value.limit == "value_size"
    assert time.monotonic() - started < 2


def test_ordinary_comparisons_of_records_are_still_allowed():
    source = ('runs = [{"id": f"run-{i}", "evals": [{"step": s, "loss": 2.0 - s / 100} for s in range(20)]} '
              'for i in range(50)]\nprint(runs[3] == runs[3], runs[1] in runs, sorted([runs[2], runs[1]], '
              'key=lambda r: r["id"])[0]["id"])')
    assert run(source)["printed"] == "True True run-1\n"


@pytest.mark.parametrize("source, expected", [
    ("x = 'a'\nprint(f'{x!r:>5}|')", "  'a'|\n"),
    ("x = 'a'\nprint(f'{x!s:>5}|')", "    a|\n"),
    ("print(f'{1.5!r:>6}|')", "   1.5|\n"),
])
def test_a_conversion_with_a_format_spec_is_applied_first_as_python_does(source, expected):
    assert run(source)["printed"] == expected


def test_a_character_format_out_of_range_is_a_program_error_naming_the_spec():
    with pytest.raises(ProgramError) as raised:
        run("x = f'{10 ** 17:c}'")
    assert "format spec" in raised.value.message and "Overflow" not in raised.value.message


# The cheapest ways found to hold memory per item counted: copies of a 1,000-key dict,
# its .items() pairs and enumerate's pairs, kept in lists. Measured with tracemalloc;
# macOS enforces no memory limit on the child, so the count is what bounds it there. In a
# real child on the Mac (26 December 2026, after def was added) the hungriest of these, also
# held in the scopes of 20 calls under way, peaked at 83 MiB resident (ru_maxrss).


@pytest.mark.parametrize("source", [
    DICT_1000 + "t = []\nfor j in range(20):\n    t.append([d.items() for i in range(1000)])",
    DICT_1000 + "t = []\nfor j in range(20):\n    t.append([dict(d) for i in range(1000)])",
    DICT_1000 + "k = d.keys()\nt = []\nfor j in range(20):\n    t.append([enumerate(k) for i in range(1000)])",
    "s = '\\U0001F600' * 5000\nt = []\nfor j in range(20):\n    t.append([s + s for i in range(1000)])",
])
def test_the_memory_a_program_can_hold_is_bounded_by_what_it_makes(source):
    import tracemalloc

    tracemalloc.start()
    try:
        with pytest.raises(LimitReached) as raised:
            run(source)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert raised.value.limit == "values_made"
    assert peak < 100 * 2 ** 20, f"{peak / 2 ** 20:.0f} MiB"
