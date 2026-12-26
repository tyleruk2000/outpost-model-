"""The lab's interpreter for code mode: what it runs, what it refuses, and each limit.

The interpreter walks the parse tree of a small subset of Python itself; model text is
never given to `exec`, `eval` or `compile`. These tests run it in this process with stub
tools; `test_code_mode_host.py` runs it in its child process, and
`test_code_mode_adversarial.py` holds the escape and exhaustion attempts.
"""

import re
from pathlib import Path

import pytest

from modellab.agents.code_mode import interpreter
from modellab.agents.code_mode.interpreter import Limits, LimitReached, ProgramError, Refused, ToolFailed

# The practice values the spec's worked example reads (authored, not measured).
DATASETS = [{"id": "ds-diary", "name": None}, {"id": "ds-recipes", "name": "Recipe cards"},
            {"id": "ds-garden", "name": "Garden notes"}]
RUNS = [{"id": "run-e", "dataset_id": "ds-diary"}, {"id": "run-d", "dataset_id": "ds-recipes"},
        {"id": "run-c", "dataset_id": "ds-garden"}, {"id": "run-b", "dataset_id": "ds-garden"},
        {"id": "run-a", "dataset_id": "ds-garden"}]
LOSSES = {"run-a": [2.91, 2.47, 2.31], "run-b": [2.84, 2.52, 2.44], "run-c": [2.95], "run-d": [2.40, 2.12],
          "run-e": [2.60]}
TOOLS = {"list_runs": [], "get_run": ["run_id"], "list_datasets": [], "get_dataset": ["dataset_id"]}

WORKED_EXAMPLE = '''\
ds = [d for d in list_datasets() if d["name"] == "Garden notes"][0]
best = None
for r in list_runs():
    if r["dataset_id"] == ds["id"]:
        last = get_run(r["id"])["evaluations"][-1]["val_loss"]
        if best is None or last < best[1]:
            best = (r["id"], last)
print(best)
'''


def stub(log=None):
    def call(name, arguments):
        if log is not None:
            log.append((name, arguments))
        if name == "list_datasets":
            return [dict(d) for d in DATASETS]
        if name == "list_runs":
            return [dict(r) for r in RUNS]
        if name == "get_run":
            if arguments.get("run_id") not in LOSSES:
                raise ToolFailed("No run has that id.")
            return {"id": arguments["run_id"], "evaluations": [
                {"step": 200 * (i + 1), "val_loss": v} for i, v in enumerate(LOSSES[arguments["run_id"]])]}
        return {"echo": arguments}
    return call


def run(source, *, limits=None, log=None, tools=TOOLS, call=None):
    return interpreter.run(source, tools, call or stub(log), limits or Limits())


def printed(source, **options):
    return run(source, **options)["printed"]


# --- programs in the subset ------------------------------------------------------------

def test_the_worked_example_prints_the_best_run_and_calls_five_tools_in_order():
    log = []
    outcome = run(WORKED_EXAMPLE, log=log)
    assert outcome["printed"] == "('run-a', 2.31)\n"
    assert [name for name, _ in log] == ["list_datasets", "list_runs", "get_run", "get_run", "get_run"]
    assert [a for _, a in log[2:]] == [{"run_id": "run-c"}, {"run_id": "run-b"}, {"run_id": "run-a"}]
    assert outcome["calls"] == 5 and outcome["steps"] > 0


@pytest.mark.parametrize("source, expected", [
    ('x = 2.84 - 2.44\nprint(f"{x:.2f}")', "0.40\n"),
    ('print(round(2.84 - 2.44, 2))', "0.4\n"),
    ('rows = [{"v": 3}, {"v": 1}, {"v": 2}]\nprint([r["v"] for r in sorted(rows, key=lambda r: r["v"])])', "[1, 2, 3]\n"),
    ('rows = [{"v": 3}, {"v": 1}]\nprint(max(rows, key=lambda r: r["v"]), min(rows, key=lambda r: r["v"]))',
     "{'v': 3} {'v': 1}\n"),
    ('print(sorted([3, 1, 2], reverse=True))', "[3, 2, 1]\n"),
    ('d = {"a": 1, "b": 2}\nfor k, v in d.items():\n    print(k, v)', "a 1\nb 2\n"),
    ('d = {"a": 1, "b": 2}\nfor k in d:\n    print(k)\nprint(list(d.keys()), list(d.values()))', "a\nb\n['a', 'b'] [1, 2]\n"),
    ('print([i * i for i in range(6) if i % 2 == 0])', "[0, 4, 16]\n"),
    ('a, b = 1, 2\na, b = b, a\nprint(a, b)', "2 1\n"),
    ('t = 0\nfor i in range(1, 5):\n    t += i\nprint(t)', "10\n"),
    ('x = 7\nif x > 10:\n    print("big")\nelif x > 5:\n    print("middle")\nelse:\n    print("small")', "middle\n"),
    ('for i in range(10):\n    if i == 1:\n        continue\n    if i == 3:\n        break\n    print(i)', "0\n2\n"),
    ('pass\nprint(None, True, False)', "None True False\n"),
    ('print(7 // 2, 7 % 3, 7 / 2, -3, +3, 2 ** 10, 2 ** -1)', "3 1 3.5 -3 3 1024 0.5\n"),
    ('print(1 < 2 <= 2, 1 == 1.0, "a" != "b", 3 in [1, 3], "x" not in "abc", not 0)', "True True True True True True\n"),
    ('x = None\nprint(x is None, x is not None, 0 or "y", 1 and 2)', "True False y 2\n"),
    ('s = [5, 6, 7, 8]\nprint(s[0], s[-1], s[1:3], s[::-1], "hello"[1:3], len(s))', "5 8 [6, 7] [8, 7, 6, 5] el 4\n"),
    ('print(sum([1, 2, 3]), abs(-2.5), int("42"), float("1.5"), str(3), int(2.9))', "6 2.5 42 1.5 3 2\n"),
    ('print(list(enumerate(["a", "b"])), list(enumerate(["a"], start=1)))', "[(0, 'a'), (1, 'b')] [(1, 'a')]\n"),
    ('d = dict([("a", 1)])\nd["b"] = 2\nd["a"] += 10\nprint(d, d.get("c"), d.get("c", 0), dict())', "{'a': 11, 'b': 2} None 0 {}\n"),
    ('x = []\nx.append(1)\nx.append("two")\nx[0] = 3\nprint(x)', "[3, 'two']\n"),
    ('print(", ".join(["a", "b"]), "AbC".lower(), "abc".upper(), "abc".startswith("ab"), "a b  c".split())',
     "a, b abc ABC True ['a', 'b', 'c']\n"),
    ('print("a,b".split(","), "a,b,c".split(",", 1))', "['a', 'b'] ['a', 'b,c']\n"),
    ('name = "run-a"\nprint(f"{name}: {2.3125:.2f} ({3:>4}) {name!r}")', "run-a: 2.31 (   3) 'run-a'\n"),
    ('print((1,), (), [], {}, [1, [2, (3, "x")]])', "(1,) () [] {} [1, [2, (3, 'x')]]\n"),
    ('print()\nprint("a", 1)', "\na 1\n"),
    ('x = 1\nx\n"a string on its own"', ""),
    ('print(max(3, 9, 4), min([4, 2]), max([], default=0))', "9 2 0\n"),
    ('print(len({"a": 1}), len("abc"), len(range(4)), list(range(3)))', "1 3 4 [0, 1, 2]\n"),
    ('print("__x", {"__class__": 1}["__class__"])', "__x 1\n"),
])
def test_programs_in_the_subset_print_what_python_would(source, expected):
    assert printed(source) == expected


def test_a_tool_is_called_with_positional_or_keyword_arguments_as_named_by_its_parameters():
    log = []
    run('get_dataset("ds-garden")\nget_dataset(dataset_id="ds-recipes")', log=log)
    assert log == [("get_dataset", {"dataset_id": "ds-garden"}), ("get_dataset", {"dataset_id": "ds-recipes"})]


def test_tool_results_are_the_programs_own_plain_values():
    # The program changing a result cannot change what the host holds.
    held = {"rows": [1, 2]}
    outcome = run('r = list_runs()\nr["rows"].append(3)\nprint(r)', call=lambda name, arguments: held)
    assert outcome["printed"] == "{'rows': [1, 2, 3]}\n" and held == {"rows": [1, 2]}


def test_a_tuple_passed_to_a_tool_arrives_as_a_list():
    log = []
    run('get_dataset((1, "a"))', log=log)
    assert log == [("get_dataset", {"dataset_id": [1, "a"]})]


# --- refusals: everything outside the subset, with the construct and its line ------------

REFUSED = {
    "import os": "import",
    "from os import path": "import",
    "class A: pass": "class",
    "while True:\n    pass": "while",
    "x = ().__class__": "attribute",
    "open('x')": "name open",
    "exec('1')": "name exec",
    "eval('1')": "name eval",
    "getattr(1, 'x')": "name getattr",
    "__builtins__": "name __builtins__",
    "x = [1].sort()": "method sort",
    "try:\n    pass\nexcept: pass": "try",
    "with x: pass": "with",
    "lambda: 1": "lambda",
    "global x": "global",
    "x = yield": "yield",
    "async def f(): pass": "async def",
    "del x": "del",
    "assert 1": "assert",
    "raise ValueError": "raise",
    "return 1": "return outside a function",
    "x = {1, 2}": "set",
    "x = 1 if 2 else 3": "conditional expression",
    "print(sum(i for i in range(3)))": "generator expression",
    "x = {k: 1 for k in 'ab'}": "dict comprehension",
    "x = {k for k in 'ab'}": "set comprehension",
    "x = [i for i in range(2) for j in range(2)]": "comprehension with more than one for",
    "x = [i for i in range(9) if i if i]": "comprehension with more than one if",
    "x: int = 1": "annotation",
    "print(*[1])": "star *",
    "a, *b = [1, 2]": "star *",
    "print(**{})": "star **",
    "x = (y := 1)": "walrus :=",
    "print(1, sep='')": "print with keywords",
    "print(1, end='')": "print with keywords",
    "x = 1 << 2": "operator <<",
    "x = 1 | 2": "operator |",
    "x = ~1": "operator ~",
    "x = 1 is 1": "is",
    "x = b'1'": "bytes",
    "x = 1j": "complex number",
    "x = ...": "...",
    "for i in range(2):\n    pass\nelse:\n    pass": "for else",
    "break": "break outside a loop",
    "continue": "continue outside a loop",
    "x = len": "name len",
    "x = list_runs": "name list_runs",
    "len = 3": "assignment to len",
    "list_runs = 3": "assignment to list_runs",
    "x = y": "name y",
    "x = sorted([1], key=len)": "key=",
    "x = f'{1!a}'": "!a",
    "x = f'{1:{2}}'": "nested format spec",
    "x = f'{1:>999}'": "format spec >999",
    "x = 'a'.format()": "method format",
    "x = {}.update({})": "method update",
    "x = 'a'.encode()": "method encode",
    "x = d.__class__": "attribute",
    "x = [1][0:1] \nx[0:1] = [2]": "slice assignment",
    "x.y = 1": "attribute",
    "lambda x: 1": "lambda",
    "x = sorted([1], key=lambda a, b: a)": "lambda with other than one argument",
    "x = get_run(1, 2)": "too many arguments to get_run",
    "x = get_run(name=1)": "argument name to get_run",
    "x = int('1', 2)": "too many arguments to int",
    "x = sorted([1], cmp=1)": "argument cmp to sorted",
    "match x:\n    case 1:\n        pass": "match",
    "x = [__y for __y in [1]]": "name __y",
    "x = 1\nx += yield": "yield",
    "if x := 1:\n    pass": "walrus :=",
    "x = await y": "await",
    "nonlocal x": "nonlocal",
    "type X = int": "type",
    "x = 1\nx.real": "attribute",
    "print(1)\n\n\nimport sys": "import",
}


@pytest.mark.parametrize("source, construct", REFUSED.items())
def test_everything_outside_the_subset_is_refused_naming_the_construct_and_its_line(source, construct):
    calls = []
    with pytest.raises(Refused) as raised:
        run(source, log=calls)
    refusal = raised.value
    assert refusal.construct == construct
    # The refusal names the line the construct is on, and nothing ran.
    lines = source.splitlines()
    assert 1 <= refusal.line <= len(lines)
    assert refusal.message.startswith(f"line {refusal.line}: ")
    assert calls == [] and refusal.printed == ""


def test_a_refusal_points_at_the_construct_on_a_later_line():
    with pytest.raises(Refused) as raised:
        run("x = 1\ny = 2\nimport os")
    assert (raised.value.line, raised.value.column) == (3, 0)


def test_a_syntax_error_is_a_refusal_with_its_line():
    with pytest.raises(Refused) as raised:
        run("x = 1\nprint(")
    assert raised.value.construct == "syntax" and raised.value.line == 2


@pytest.mark.parametrize("source, words", [
    ("import json", "Nothing can be imported"),
    ("while True:\n    pass", "for"),
    ("try:\n    pass\nexcept: pass", "if"),
    ("return 1", "inside a def"),
    ("for i in range(2):\n    def f():\n        pass", "top level"),
    ("x = [1].sort()", "sorted("),
    ("print(1, sep='')", "print"),
    ("print(sum(i for i in range(3)))", "square brackets"),
    ("x = y", "not a tool, a built-in"),
    ("x = os.path", "methods"),
])
def test_a_refusal_says_what_the_subset_allows_instead(source, words):
    with pytest.raises(Refused) as raised:
        run(source)
    assert words in raised.value.message
    assert "outside the lab's interpreter" in raised.value.message


def test_the_refusal_for_attribute_access_shows_the_code():
    with pytest.raises(Refused) as raised:
        run("x = 1\ny = 2\nz = os.path")
    assert raised.value.message.startswith("line 3: attribute access `os.path` is outside the lab's interpreter")


def test_a_string_value_holding_two_underscores_is_allowed_but_a_name_is_not():
    assert printed('print("__class__")') == "__class__\n"
    with pytest.raises(Refused) as raised:
        run("__x = 1")
    assert raised.value.construct == "name __x"


# --- runtime errors ------------------------------------------------------------------

@pytest.mark.parametrize("source, words", [
    ('d = {}\nx = d["missing"]', "no key 'missing'"),
    ("x = [1][5]", "index"),
    ("x = 1 / 0", "division by zero"),
    ('x = "a" + 1', "+"),
    ("x = 1\nfor i in 5:\n    pass", "for"),
    ('for c in "abc":\n    pass', "str"),
    ('x = "%s" % 1', "f-string"),
    ("a, b = [1, 2, 3]", "unpack"),
    ("x = [3, 'a']\ny = sorted(x)", "compare"),
    ("print(x)\nx = 1", "used before it is given a value"),
    ("x = round(1.5, 99)", "round"),
    ('x = int("abc")', "int"),
    ("x = max([])", "empty"),
    ('get_run("run-z")', "No run has that id."),
    ('x = {[1]: 2}', "key"),
    ('x = range(1, 2, 0)', "step"),
    ('x = (-8) ** 0.5', "complex"),
])
def test_a_runtime_error_ends_the_program_with_its_line(source, words):
    with pytest.raises(ProgramError) as raised:
        run(source)
    assert words in raised.value.message
    assert raised.value.message.startswith(f"line {raised.value.line}: ")


def test_a_program_error_keeps_what_was_printed_before_it():
    with pytest.raises(ProgramError) as raised:
        run('print("first")\nx = 1 / 0')
    assert raised.value.printed == "first\n" and raised.value.line == 2


# --- limits, each its own ending -----------------------------------------------------

@pytest.mark.parametrize("source, limit", [
    ('x = "a" * 10001', "string_size"),
    ('x = "a" * 5000\ny = x + x + "b"', "string_size"),
    ('x = "ab" * 5000\nfor i in range(5):\n    x += "c"', "string_size"),
    ("x = list(range(1001))", "list_size"),
    ("x = [0] * 1001", "list_size"),
    ("x = []\nfor i in range(1001):\n    x.append(i)", "list_size"),
    ("x = [i for i in range(10 ** 6)]", "list_size"),
    ("d = {}\nfor i in range(1001):\n    d[i] = i", "list_size"),
    ("x = 10 ** 19", "integer_size"),
    ("x = 10 ** 17\nx = x * 100", "integer_size"),
    ("x = 1000000000000000000", "integer_size"),
    ("x = 999999999999999999\nx += 1", "integer_size"),
    ("x = int(1e30)", "integer_size"),
    ("for i in range(10 ** 6):\n    pass", "steps"),
    ("for i in range(21):\n    list_runs()", "tool_calls"),
    ('print("x" * 5000)', "output"),
    ("for i in range(100):\n    print(\"y\" * 99)", "output"),
    ("x = 1\n" + "#" * 4001, "program_size"),
    ("x = " + "+".join(["1"] * 1500), "program_nodes"),
    ("x = " + "not " * 60 + "1", "program_nesting"),
    ("x = []\nfor i in range(30):\n    x = [x]\nprint(x)", "value_nesting"),
    ("x = []\nx.append(x)\nprint(x)", "value_nesting"),
    ("x = []\nx.append(x)\nget_run(x)", "value_nesting"),
    ("x = []\nx.append(x)\nprint(x == x[0])", "value_nesting"),
])
def test_each_limit_ends_the_program_with_its_own_ending(source, limit):
    with pytest.raises(LimitReached) as raised:
        run(source)
    assert raised.value.limit == limit
    assert raised.value.message


def test_the_number_of_tool_calls_allowed_is_exactly_the_limit():
    log = []
    assert run("for i in range(20):\n    list_runs()", log=log)["calls"] == 20
    with pytest.raises(LimitReached):
        run("for i in range(21):\n    list_runs()", log=(log := []))
    assert len(log) == 20


def test_output_keeps_what_fitted_before_its_limit():
    with pytest.raises(LimitReached) as raised:
        run('print("a" * 3999)\nprint("bc")')
    assert raised.value.printed == "a" * 3999 + "\n" and raised.value.limit == "output"


def test_the_wall_clock_counts_time_spent_in_tool_calls():
    now = [0.0]

    def clock():
        return now[0]

    def slow(name, arguments):
        now[0] += 6.0
        return []

    with pytest.raises(LimitReached) as raised:
        interpreter.run("list_runs()\nlist_runs()\nx = 1", TOOLS, slow, Limits(), clock=clock)
    assert raised.value.limit == "wall"


def test_a_tool_result_over_a_value_limit_ends_the_program():
    with pytest.raises(LimitReached) as raised:
        run("x = list_runs()", call=lambda name, arguments: ["x"] * 1001)
    assert raised.value.limit == "list_size"


def test_a_tool_result_that_is_not_plain_data_is_an_error():
    with pytest.raises(ProgramError) as raised:
        run("x = list_runs()", call=lambda name, arguments: {"f": print})
    assert "plain data" in raised.value.message


def test_smaller_limits_are_honoured():
    with pytest.raises(LimitReached) as raised:
        run("for i in range(50):\n    pass", limits=Limits(steps=40))
    assert raised.value.limit == "steps"


def test_limits_round_trip_as_plain_data_and_refuse_unknown_fields():
    limits = Limits(steps=7)
    assert Limits.from_dict(limits.to_dict()).to_dict() == limits.to_dict()
    with pytest.raises(ValueError):
        Limits.from_dict({**limits.to_dict(), "extra": 1})
    with pytest.raises(ValueError):
        Limits.from_dict({**limits.to_dict(), "steps": "many"})


def test_the_defaults_are_the_designs_numbers():
    d = Limits().to_dict()
    assert (d["program_chars"], d["program_nodes"], d["steps"], d["tool_calls"], d["string_chars"],
            d["list_items"], d["integer_bound"], d["output_chars"], d["wall_seconds"]) == (
        4000, 2000, 20000, 20, 10000, 1000, 10 ** 18, 4000, 10.0)


# --- the interpreter's own source ------------------------------------------------------

CODE_MODE = Path(interpreter.__file__).parent
FORBIDDEN = re.compile(r"\b(exec|eval|compile|__import__|getattr|setattr|globals|locals|vars)\s*\("
                       r"|\bimportlib\b|\bpickle\b|\bmarshal\b|\bos\.system\b|\bshell\s*=\s*True")


def test_code_mode_never_runs_text_through_pythons_own_evaluators():
    files = sorted(CODE_MODE.glob("*.py"))
    assert {"interpreter.py", "interface.py", "child.py", "host.py"} <= {path.name for path in files}
    found = [f"{path.name}: {line}" for path in files for line in path.read_text().splitlines()
             if FORBIDDEN.search(line)]
    assert found == []


def test_the_forbidden_pattern_finds_what_it_looks_for():
    for line in ("exec(text)", "x = eval (s)", "compile(s, 'f', 'exec')", "import importlib", "getattr(x, n)",
                 "pickle.loads(b)", "run(cmd, shell=True)", "__import__('os')"):
        assert FORBIDDEN.search(line), line


def test_the_interpreter_imports_only_what_it_needs():
    for name, allowed in (("interpreter.py", {"ast", "time"}), ("child.py", {"json", "sys", "resource"})):
        source = (CODE_MODE / name).read_text()
        imported = set(re.findall(r"^(?:import|from) ([\w.]+)", source, re.MULTILINE))
        assert imported - {"modellab.agents.code_mode", "modellab.agents.code_mode.interpreter",
                           "collections.abc", "__future__"} <= allowed, name
