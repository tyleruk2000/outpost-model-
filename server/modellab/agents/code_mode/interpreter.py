"""The lab's interpreter: it runs a program a model wrote, in a small subset of Python, by walking its parse tree.

This is the security boundary for model-written text in code mode. The text is parsed
with `ast.parse` and nothing else of Python's own machinery: it is never given to
Python's evaluators, nothing is imported for it, and no name reaches it that the host
did not hand over. The walker below looks each node up in an explicit table; a node
type that is not in the table is refused before anything runs, with a reason naming
the construct and its line. The table names only node types that exist in every
Python the lab supports (3.13 onwards), so a node added in a later Python is refused.

What a program can reach:
- its own variables, holding only plain values: numbers, strings, `True`, `False`,
  `None`, lists, tuples, dicts and ranges;
- the functions it defines with `def` at its top level, which can only be called, never
  held as values. Calls nest at most `Limits.call_depth` deep, and the bodies of the calls
  under way at most `Limits.call_nesting` levels of the parse tree in all, which keeps the
  walker's own recursion well inside Python's;
- the tools it was offered, called by name, which take and return plain data, copied
  and checked each way;
- the built-ins in `BUILTINS` and the methods in `METHODS`, each written here, so no
  Python function or object of the host is ever a value in the program.

Every limit (`Limits`) ends the program with its own ending (`LimitReached.limit`).
A runtime fault, such as a missing key, ends it with `ProgramError`. The child process
that runs this (`child.py`) adds the operating system's limits.

What this is not: the child runs as the same user as the server, so it could read the
lab's data folder and the owner's files and open connections if anything in it asked.
Nothing at the operating-system level prevents that; it rests on this module giving a
program no way to name a file, a socket or a module. The operating system adds only a
processor-time limit, and a memory limit on Linux (macOS does not enforce one). One
operation inside Python itself is not stepped, so a slow one the checks here did not
foresee is ended only by the parent's wall deadline or the processor-time limit.
Model text is run only through `host.run_program`, never by calling `run` in the
server's own process, where none of those outer limits apply.
"""

import ast
import time
from collections.abc import Callable, Mapping, Sequence

# The built-in functions a program may call. Each is written in this module.
BUILTINS = ("print", "len", "min", "max", "sum", "sorted", "round", "abs", "str", "int", "float", "range",
            "enumerate", "list", "dict")
# The methods a program may call, by the type of value they belong to.
METHODS: dict[type, tuple[str, ...]] = {
    dict: ("get", "items", "keys", "values"),
    list: ("append",),
    str: ("join", "lower", "upper", "startswith", "split"),
}
METHOD_NAMES = frozenset(name for names in METHODS.values() for name in names)

# The subset in one paragraph, for the model's instructions and for refusals.
SUBSET = (
    "The lab's interpreter runs a small part of Python: assignments (also a, b = ... and +=), for loops over "
    "lists, tuples, range(...) and dicts, if / elif / else, break, continue, pass, list comprehensions with one "
    "for and at most one if, numbers, strings, True, False, None, lists, tuples and dicts, + - * / // % **, "
    "comparisons, and, or, not, in, is None, indexing and slices, and f-strings. It can call the tools listed "
    "and these built-ins: " + ", ".join(BUILTINS) + "; lambda only as key= to sorted, min or max; and the "
    "methods " + ", ".join(f".{name}()" for name in sorted(METHOD_NAMES)) + ". It can define functions with "
    "def at the top level, taking plain parameters, and return from them. Nothing can be imported, and there "
    "are no class, while, try or with."
)

# Built-ins: the keyword arguments each takes, and the most positional ones (None: any number).
_BUILTIN_SIGNATURES: dict[str, tuple[tuple[str, ...], int | None]] = {
    "print": ((), None), "len": ((), 1), "min": (("key", "default"), None), "max": (("key", "default"), None),
    "sum": ((), 2), "sorted": (("key", "reverse"), 1), "round": (("ndigits",), 2), "abs": ((), 1),
    "str": ((), 1), "int": ((), 1), "float": ((), 1), "range": ((), 3), "enumerate": (("start",), 2),
    "list": ((), 1), "dict": ((), 1),
}
_METHOD_SIGNATURES: dict[str, tuple[tuple[str, ...], int]] = {
    "get": ((), 2), "items": ((), 0), "keys": ((), 0), "values": ((), 0), "append": ((), 1), "join": ((), 1),
    "lower": ((), 0), "upper": ((), 0), "startswith": ((), 1), "split": (("sep", "maxsplit"), 2),
}
_KEYED = ("sorted", "min", "max")

# What one item made costs, counted against `values_made`, where it holds more than one
# reference: a pair from .items() or enumerate() is a new tuple of two, and a dict's entry
# costs about four times a list's item. So the count bounds the memory a program can hold.
_PAIR_UNITS = 3
_ENTRY_UNITS = 2

# Every node type of Python's parse tree, by class name, on exactly one of two lists. The
# walker runs only the first; the check refuses every other node it meets, so a node type
# a later Python adds is refused (and a test names it until it is put on a list).
HANDLED_NODES = frozenset({
    "Module", "Expr", "Assign", "AugAssign", "For", "If", "Break", "Continue", "Pass",
    "FunctionDef", "Return",  # only at the top level, with plain parameters (`arguments`, `arg`)
    "Constant", "Name", "List", "Tuple", "Dict", "BinOp", "UnaryOp", "BoolOp", "Compare", "Call", "Subscript",
    "JoinedStr", "FormattedValue", "ListComp", "comprehension", "Slice", "keyword", "Load", "Store",
    "Attribute",  # only as the method in a call: .get(), .items() and the rest of METHODS
    "Lambda", "arguments", "arg",  # only as key= to sorted, min and max
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow", "UAdd", "USub", "Not", "And", "Or",
    "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE", "In", "NotIn", "Is", "IsNot",
})
REFUSED_NODES = frozenset({
    # the abstract kinds, never made by the parser
    "AST", "mod", "stmt", "expr", "expr_context", "boolop", "operator", "unaryop", "cmpop", "excepthandler",
    "pattern", "type_ignore", "type_param", "slice",
    # other modes and old names Python keeps for compatibility (3.13 has some, later ones fewer)
    "Interactive", "Expression", "FunctionType", "Suite", "Index", "ExtSlice", "Num", "Str", "Bytes",
    "NameConstant", "Ellipsis", "AugLoad", "AugStore", "Param", "TypeIgnore",
    # statements
    "AsyncFunctionDef", "ClassDef", "Delete", "AnnAssign", "AsyncFor", "While",
    "With", "AsyncWith", "withitem", "Match", "match_case", "Raise", "Try", "TryStar", "ExceptHandler",
    "Assert", "Import", "ImportFrom", "alias", "Global", "Nonlocal", "TypeAlias", "TypeVar", "ParamSpec",
    "TypeVarTuple",
    # match patterns
    "MatchValue", "MatchSingleton", "MatchSequence", "MatchMapping", "MatchClass", "MatchStar", "MatchAs",
    "MatchOr",
    # expressions
    "NamedExpr", "IfExp", "Set", "SetComp", "DictComp", "GeneratorExp", "Await", "Yield", "YieldFrom",
    "Starred", "TemplateStr", "Interpolation", "Del",
    # operators
    "LShift", "RShift", "BitOr", "BitXor", "BitAnd", "MatMult", "Invert",
})

# A tool call's arguments are small (ids); this many items and characters in all at most,
# so a call always fits the 65,536-byte line the child sends it on.
ARGUMENT_UNITS = 4000

_NUMBERS = (int, float, bool)
_TYPE_NAMES = {int: "int", float: "float", bool: "bool", str: "str", list: "list", tuple: "tuple", dict: "dict",
               type(None): "None", range: "range"}


class Limits:
    """The interpreter's limits. The defaults are the design's numbers (lab-lsz.7)."""

    DEFAULTS: dict[str, int | float] = {
        "program_chars": 4000, "program_nodes": 2000, "program_nesting": 50, "steps": 20000, "tool_calls": 20,
        "string_chars": 10000, "list_items": 1000, "integer_bound": 10 ** 18, "value_nesting": 20,
        "value_items": 100_000, "values_made": 4_000_000, "output_chars": 4000, "wall_seconds": 10.0,
        "call_depth": 20, "call_nesting": 200,
    }

    def __init__(self, **values: int | float) -> None:
        unknown = set(values) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"unknown limits: {sorted(unknown)}")
        checked: dict[str, int | float] = {}
        for name, default in self.DEFAULTS.items():
            value = values.get(name, default)
            kind = type(default)
            if type(value) is bool or type(value) not in ((int, float) if kind is float else (int,)) or not value > 0:
                raise ValueError(f"limit {name} must be a positive {kind.__name__}")
            checked[name] = kind(value)
        self._values = checked
        self.__dict__.update(checked)

    def to_dict(self) -> dict[str, int | float]:
        return dict(self._values)

    @classmethod
    def from_dict(cls, values: Mapping[str, int | float]) -> "Limits":
        if not isinstance(values, Mapping):
            raise ValueError("limits must be a mapping")
        return cls(**dict(values))


_LIMIT_TEXT = {
    "program_size": "the program is longer than {program_chars:,} characters",
    "program_nodes": "the program has more than {program_nodes:,} parts in its parse tree",
    "program_nesting": "the program is nested more than {program_nesting} levels deep",
    "steps": "the program took more than {steps:,} steps",
    "tool_calls": "the program called the tools more than {tool_calls} times",
    "string_size": "a string would be longer than {string_chars:,} characters",
    "list_size": "a list, tuple or dict would hold more than {list_items:,} items",
    "integer_size": "a whole number would be {integer_bound:,} or more, or that far below zero",
    "value_nesting": "a value would be nested more than {value_nesting} levels deep, or would hold itself",
    "value_size": "a value compared, sorted or used as a key would hold more than {value_items:,} items, "
                  "counting a part it shares each time it appears",
    "values_made": "the program made more than {values_made:,} items and characters in all",
    "argument_size": "a tool call's arguments would hold more than " + f"{ARGUMENT_UNITS:,}" + " items and characters",
    "output": "the program printed more than {output_chars:,} characters",
    "wall": "the program ran for more than {wall_seconds:g} seconds, counting its tool calls",
    "call_depth": "functions were called more than {call_depth} deep, one inside another",
    "call_nesting": "functions called one inside another would nest the program more than {call_nesting} "
                    "levels deep in all",
}


# Every ending `LimitReached.limit` can name; the child process adds "cpu" (`host.py`).
LIMIT_NAMES = frozenset(_LIMIT_TEXT) | {"memory"}


class _Ending(Exception):
    """How a program ended other than by finishing. Carries what it printed and counted until then."""

    printed = ""
    steps = 0
    calls = 0

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class Refused(_Ending):
    """The program uses something outside the subset. Found before anything runs."""

    def __init__(self, line: int, column: int, construct: str, message: str) -> None:
        super().__init__(message)
        self.line, self.column, self.construct = line, column, construct


class NotCalled(_Ending):
    """The program only defines functions and calls none of them, so nothing would run. Found before anything runs.

    Its top level holds only `def` statements (and perhaps `pass` or a bare constant, such
    as a docstring). A program whose top level does anything else runs as usual, even if it
    prints nothing. `functions` names the functions it defines, in order.
    """

    def __init__(self, functions: list[str], message: str) -> None:
        super().__init__(message)
        self.functions = functions


class LimitReached(_Ending):
    """The program reached one of its limits; `limit` names which."""

    def __init__(self, limit: str, message: str, line: int = 0) -> None:
        super().__init__(message)
        self.limit, self.line = limit, line


class ProgramError(_Ending):
    """The program went wrong while running, such as reading a key that is not there."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(message)
        self.line = line


class ToolFailed(Exception):
    """Raised by the host's tool callback when a tool call failed; its text is shown to the program's author."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class _CallerError(Exception):
    """An exception from the host's own tool callback, carried out of the walker unchanged."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value: object) -> None:
        super().__init__()
        self.value = value


def limit_message(limit: str, limits: Limits, line: int = 0) -> str:
    text = _LIMIT_TEXT[limit].format(**limits.to_dict())
    return f"line {line}: {text}" if line else text[0].upper() + text[1:]


def run(source: str, tools: Mapping[str, Sequence[str]], call: Callable[[str, dict], object],
        limits: Limits | None = None, *, clock: Callable[[], float] = time.monotonic) -> dict:
    """Check and run `source`; return `{"printed", "steps", "calls"}`, or raise how it ended.

    `tools` maps each offered tool's name to its parameter names in order (for positional
    arguments). `call(name, arguments)` runs one tool call for the program and returns its
    result as plain data, or raises `ToolFailed`. The exceptions raised (`Refused`,
    `LimitReached`, `ProgramError`, and `NotCalled` for a program of functions alone) carry
    `printed`, `steps` and `calls` so far.
    """
    limits = limits or Limits()
    tree = check(source, tools, limits)
    uncalled = _only_defines(tree)
    if uncalled:
        raise NotCalled(uncalled, _not_called_message(tree, uncalled))
    machine = _Machine(tools, call, limits, clock, _defined(tree))
    try:
        machine.block(tree.body)
    except _Ending as ending:
        raise machine.finish(ending) from None
    except _CallerError as carried:
        raise carried.error from None
    except MemoryError:
        raise machine.finish(LimitReached("memory", "the program ran out of the memory it is allowed",
                                          machine.line)) from None
    except RecursionError:
        raise machine.finish(ProgramError(machine.line, f"line {machine.line}: the program went deeper than "
                                          "the lab's interpreter can follow")) from None
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, ZeroDivisionError, OverflowError) as error:
        # A fault the walker did not foresee is still the program's ending, never the host's.
        raise machine.finish(ProgramError(machine.line, f"line {machine.line}: the lab's interpreter could not "
                                          f"do this ({type(error).__name__})")) from None
    return {"printed": "".join(machine.printed), "steps": machine.steps, "calls": machine.calls}


def check(source: str, tools: Mapping[str, Sequence[str]], limits: Limits | None = None) -> ast.Module:
    """Parse `source` and check it is inside the subset and its size limits; return its tree."""
    limits = limits or Limits()
    if type(source) is not str:
        raise TypeError("source must be text")
    if len(source) > limits.program_chars:
        raise LimitReached("program_size", limit_message("program_size", limits))
    try:
        tree = ast.parse(source, filename="<program>", mode="exec")
    except SyntaxError as error:
        line = error.lineno or 1
        raise Refused(line, max((error.offset or 1) - 1, 0), "syntax",
                      f"line {line}: this is not Python the lab's interpreter can read ({error.msg}).") from None
    except ValueError:
        raise Refused(1, 0, "syntax", "line 1: the program holds a character Python cannot read.") from None
    except (RecursionError, MemoryError):
        raise LimitReached("program_nesting", limit_message("program_nesting", limits)) from None
    count = 0
    for _node in ast.walk(tree):
        count += 1
        if count > limits.program_nodes:
            raise LimitReached("program_nodes", limit_message("program_nodes", limits))
    # Depth is measured without recursion, so a deeply nested program cannot exhaust the stack here.
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > limits.program_nesting:
            line = node.lineno if isinstance(node, (ast.stmt, ast.expr)) else 0
            raise LimitReached("program_nesting", limit_message("program_nesting", limits, line), line)
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    _Checker(tools).module(tree)
    return tree


# --- the static check: everything outside the subset is refused here ----------------------

# Names for refused node types, looked up by class name so no version-specific class is named.
_CONSTRUCTS = {
    "Import": "import", "ImportFrom": "import", "FunctionDef": "def inside a block", "AsyncFunctionDef": "async def",
    "ClassDef": "class", "While": "while", "Try": "try", "TryStar": "try", "With": "with", "AsyncWith": "with",
    "AsyncFor": "async for", "Lambda": "lambda", "Global": "global", "Nonlocal": "nonlocal", "Yield": "yield",
    "YieldFrom": "yield", "Await": "await", "GeneratorExp": "generator expression",
    "DictComp": "dict comprehension", "SetComp": "set comprehension", "Set": "set",
    "IfExp": "conditional expression", "NamedExpr": "walrus :=", "Starred": "star *", "Delete": "del",
    "Assert": "assert", "Raise": "raise", "AnnAssign": "annotation", "Match": "match",
    "TypeAlias": "type", "TemplateStr": "t-string", "Interpolation": "t-string", "Slice": "slice inside a tuple",
}
_HINTS = {
    "import": "Nothing can be imported: the tools and the built-ins are already there.",
    "def inside a block": "Define each function at the top level of the program, not indented under another "
                          "def, a for or an if.",
    "async def": "Define functions with plain def.",
    "return outside a function": "return works only inside a def.",
    "parameter": "A function takes plain names only, as in def best(runs):, and is called with a value for each.",
    "class": "Programs cannot define classes; use dicts and lists.",
    "while": "Loop with for over a list or over range(...) instead.",
    "try": "A failing step ends the program and its error is sent back; check values with if instead.",
    "with": "Programs cannot open files or other resources.",
    "lambda": "lambda is allowed only as key= to sorted, min or max.",
    "generator expression": "Use a list comprehension in square brackets instead, such as sum([x for x in xs]).",
    "print with keywords": "print takes values only: sep= and end= are not supported; build the text with "
                           "an f-string.",
    "key=": "key= takes a lambda, such as key=lambda r: r[\"loss\"].",
    "is": "is works only as is None or is not None; use == to compare values.",
}
_OPERATORS = {"Add": "+", "Sub": "-", "Mult": "*", "Div": "/", "FloorDiv": "//", "Mod": "%", "Pow": "**",
              "LShift": "<<", "RShift": ">>", "BitOr": "|", "BitXor": "^", "BitAnd": "&", "MatMult": "@",
              "Invert": "~"}
_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_COMPARISONS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot)
_SPEC_TYPES = "bcdeEfFgGnosxX%"


def _simple_spec(spec: str) -> bool:
    """Whether a format spec is a simple one: [[fill]align][sign][0][width][,|_][.precision][type], 2 digits at most."""
    i = 0
    if len(spec) >= 2 and spec[1] in "<>^=":
        i = 2
    elif spec[:1] in "<>^=":
        i = 1
    if spec[i:i + 1] in ("+", "-", " "):
        i += 1
    digits = 0
    while spec[i:i + 1].isdigit() and spec[i:i + 1] in "0123456789":
        i += 1
        digits += 1
    if digits > 2:
        return False
    if spec[i:i + 1] in (",", "_"):
        i += 1
    if spec[i:i + 1] == ".":
        i += 1
        digits = 0
        while spec[i:i + 1] and spec[i:i + 1] in "0123456789":
            i += 1
            digits += 1
        if not 1 <= digits <= 2:
            return False
    if spec[i:i + 1] and spec[i:i + 1] in _SPEC_TYPES:
        i += 1
    return i == len(spec)


class _Checker:
    """Walks the tree once before anything runs and refuses everything outside the subset."""

    def __init__(self, tools: Mapping[str, Sequence[str]]) -> None:
        self.tools = tools
        self.bound: set[str] = set()
        self.loops = 0
        # The program's own functions, by name, with their parameters; each defined once, at the top level.
        self.functions: dict[str, list[str]] = {}
        self.defined: set[str] = set()
        self.in_function = False
        # A def is not here: one met inside a block is refused; `module` checks those at the top level.
        self.statements = {
            ast.Expr: self._expression_statement, ast.Assign: self._assign, ast.AugAssign: self._augmented,
            ast.For: self._for, ast.If: self._if, ast.Break: self._break, ast.Continue: self._break,
            ast.Pass: lambda node: None, ast.Return: self._return,
        }
        self.expressions = {
            ast.Constant: self._constant, ast.Name: self._name, ast.List: self._sequence, ast.Tuple: self._sequence,
            ast.Dict: self._dict, ast.BinOp: self._binop, ast.UnaryOp: self._unary, ast.BoolOp: self._boolop,
            ast.Compare: self._compare, ast.Call: self._call, ast.Attribute: self._attribute,
            ast.Subscript: self._subscript, ast.JoinedStr: self._fstring, ast.ListComp: self._comprehension,
        }

    def refuse(self, node: ast.AST, construct: str, what: str | None = None, hint: str | None = None) -> None:
        line, column = (node.lineno, node.col_offset) if isinstance(node, (ast.stmt, ast.expr)) else (1, 0)
        what = what or f"`{construct}`"
        hint = hint or _HINTS.get(construct) or SUBSET
        raise Refused(line, column, construct, f"line {line}: {what} is outside the lab's interpreter. {hint}")

    def refuse_node(self, node: ast.AST) -> None:
        name = type(node).__name__
        self.refuse(node, _CONSTRUCTS.get(name, name))

    def module(self, tree: ast.Module) -> None:
        for statement in tree.body:
            if isinstance(statement, ast.FunctionDef):
                self.functions.setdefault(statement.name, [a.arg for a in statement.args.args])
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self.bound.add(node.id)
            elif isinstance(node, ast.arg):
                self.bound.add(node.arg)
        for statement in tree.body:
            if isinstance(statement, ast.FunctionDef):
                self._def(statement)
            else:
                self.block([statement])

    def block(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            handler = self.statements.get(type(statement))
            if handler is None:
                self.refuse_node(statement)
            handler(statement)

    def expression(self, node: ast.expr) -> None:
        handler = self.expressions.get(type(node))
        if handler is None:
            self.refuse_node(node)
        handler(node)

    # statements

    def _expression_statement(self, node: ast.Expr) -> None:
        self.expression(node.value)

    def _assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self.target(target)
        self.expression(node.value)

    def _augmented(self, node: ast.AugAssign) -> None:
        self._operator(node, node.op)
        self.target(node.target)
        self.expression(node.value)

    def _for(self, node: ast.For) -> None:
        if node.orelse:
            self.refuse(node, "for else", "`for ... else`")
        self.target(node.target)
        self.expression(node.iter)
        self.loops += 1
        self.block(node.body)
        self.loops -= 1

    def _if(self, node: ast.If) -> None:
        self.expression(node.test)
        self.block(node.body)
        self.block(node.orelse)

    def _def(self, node: ast.FunctionDef) -> None:
        name = node.name
        if "__" in name:
            self.refuse(node, f"name {name}", f"the name `{name}`", "Names with two underscores are not available.")
        if name in BUILTINS or name in self.tools:
            self.refuse(node, f"def {name}", f"defining a function named `{name}`",
                        f"`{name}` is a built-in or a tool; call it as it is, or choose another name.")
        if name in self.defined:
            self.refuse(node, f"second def of {name}", f"a second `def {name}`",
                        "Define each function once, with a name of its own.")
        self.defined.add(name)
        hint = _HINTS["parameter"]
        if node.decorator_list:
            self.refuse(node, "decorator", "a decorator", "Functions take no decorators.")
        if node.type_params:
            self.refuse(node, "type parameter", "a type parameter", hint)
        arguments = node.args
        if arguments.posonlyargs:
            self.refuse(node, "positional-only parameter", "a positional-only parameter `/`", hint)
        if arguments.vararg:
            self.refuse(node, "star *", "a `*` parameter", hint)
        if arguments.kwonlyargs:
            self.refuse(node, "keyword-only parameter", "a keyword-only parameter", hint)
        if arguments.kwarg:
            self.refuse(node, "star **", "a `**` parameter", hint)
        if arguments.defaults:
            self.refuse(node, "parameter default", "a parameter with a default value", hint)
        if node.returns is not None or any(a.annotation is not None for a in arguments.args):
            self.refuse(node, "annotation", "an annotation", hint)
        for argument in arguments.args:
            self._own_name(node, argument.arg)
        outer = self.in_function, self.loops
        self.in_function, self.loops = True, 0
        self.block(node.body)
        self.in_function, self.loops = outer

    def _return(self, node: ast.Return) -> None:
        if not self.in_function:
            self.refuse(node, "return outside a function", "`return` outside a function")
        if node.value is not None:
            self.expression(node.value)

    def _break(self, node: ast.stmt) -> None:
        if not self.loops:
            word = "break" if isinstance(node, ast.Break) else "continue"
            self.refuse(node, f"{word} outside a loop", f"`{word}` outside a for loop")

    def target(self, node: ast.expr) -> None:
        if isinstance(node, ast.Name):
            self._own_name(node, node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for element in node.elts:
                self.target(element)
        elif isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                self.refuse(node, "slice assignment", "assigning to a slice")
            self.expression(node.value)
            self.expression(node.slice)
        elif isinstance(node, ast.Attribute):
            self._attribute(node)
        else:
            self.refuse_node(node)

    def _own_name(self, node: ast.AST, name: str) -> None:
        if "__" in name:
            self.refuse(node, f"name {name}", f"the name `{name}`", "Names with two underscores are not available.")
        if name in BUILTINS or name in self.tools:
            self.refuse(node, f"assignment to {name}", f"giving the name `{name}` a value",
                        f"`{name}` is a built-in or a tool; choose another name.")
        if name in self.functions:
            self.refuse(node, f"assignment to {name}", f"giving the name `{name}` a value",
                        f"`{name}` is a function the program defines; choose another name.")

    # expressions

    def _constant(self, node: ast.Constant) -> None:
        value = node.value
        if value is None or type(value) in (bool, int, float, str):
            return
        construct = {bytes: "bytes", complex: "complex number"}.get(type(value), "...")
        self.refuse(node, construct)

    def _name(self, node: ast.Name, *, called: bool = False) -> None:
        name = node.id
        if "__" in name:
            self.refuse(node, f"name {name}", f"the name `{name}`", "Names with two underscores are not available.")
        if name in BUILTINS or name in self.tools:
            if not called:
                self.refuse(node, f"name {name}", f"using `{name}` as a value",
                            f"Built-ins and tools can only be called, as in {name}(...).")
        elif name in self.functions:
            if not called:
                self.refuse(node, f"name {name}", f"using `{name}` as a value",
                            f"Functions the program defines can only be called, as in {name}(...).")
        elif name not in self.bound:
            self.refuse(node, f"name {name}", f"the name `{name}`",
                        f"`{name}` is not a tool, a built-in or a variable the program sets. {SUBSET}")

    def _sequence(self, node: ast.List | ast.Tuple) -> None:
        for element in node.elts:
            self.expression(element)

    def _dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values):
            if key is None:
                self.refuse(node, "star **", "`**` unpacking")
            self.expression(key)
            self.expression(value)

    def _operator(self, node: ast.AST, op: ast.AST) -> None:
        if not isinstance(op, _BINOPS):
            symbol = _OPERATORS.get(type(op).__name__, type(op).__name__)
            self.refuse(node, f"operator {symbol}", f"the operator `{symbol}`")

    def _binop(self, node: ast.BinOp) -> None:
        self._operator(node, node.op)
        self.expression(node.left)
        self.expression(node.right)

    def _unary(self, node: ast.UnaryOp) -> None:
        if not isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            self.refuse(node, "operator ~", "the operator `~`")
        self.expression(node.operand)

    def _boolop(self, node: ast.BoolOp) -> None:
        for value in node.values:
            self.expression(value)

    def _compare(self, node: ast.Compare) -> None:
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            if not isinstance(op, _COMPARISONS):
                self.refuse_node(op)
            if isinstance(op, (ast.Is, ast.IsNot)) and not any(
                    isinstance(side, ast.Constant) and side.value is None for side in (left, right)):
                self.refuse(node, "is", "`is` between two values")
            left = right
        self.expression(node.left)
        for right in node.comparators:
            self.expression(right)

    def _attribute(self, node: ast.Attribute) -> None:
        code = ast.unparse(node) if len(ast.unparse(node)) <= 60 else f"....{node.attr}"
        self.refuse(node, "attribute", f"attribute access `{code}`",
                    "Only these methods can be called: " + ", ".join(f".{m}()" for m in sorted(METHOD_NAMES)) + ".")

    def _subscript(self, node: ast.Subscript) -> None:
        self.expression(node.value)
        if isinstance(node.slice, ast.Slice):
            for part in (node.slice.lower, node.slice.upper, node.slice.step):
                if part is not None:
                    self.expression(part)
        else:
            self.expression(node.slice)

    def _fstring(self, node: ast.JoinedStr) -> None:
        for value in node.values:
            if isinstance(value, ast.Constant) and type(value.value) is str:
                continue
            if not isinstance(value, ast.FormattedValue):
                self.refuse_node(value)
            if value.conversion == 97:
                self.refuse(node, "!a", "the conversion `!a`")
            if value.format_spec is not None:
                parts = value.format_spec.values if isinstance(value.format_spec, ast.JoinedStr) else [None]
                if not all(isinstance(part, ast.Constant) and type(part.value) is str for part in parts):
                    self.refuse(node, "nested format spec", "a format spec worked out while running")
                spec = "".join(part.value for part in parts)
                if not _simple_spec(spec):
                    self.refuse(node, f"format spec {spec}", f"the format spec `{spec}`",
                                "Format specs may give an alignment, a sign, a width and a precision of up to "
                                "two digits each, and a type, as in :.2f or :>8.")
            self.expression(value.value)

    def _comprehension(self, node: ast.ListComp) -> None:
        if len(node.generators) != 1:
            self.refuse(node, "comprehension with more than one for")
        generator = node.generators[0]
        if generator.is_async:
            self.refuse(node, "async for")
        if len(generator.ifs) > 1:
            self.refuse(node, "comprehension with more than one if")
        self.target(generator.target)
        self.expression(generator.iter)
        for test in generator.ifs:
            self.expression(test)
        self.expression(node.elt)

    def _call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute):
            if "__" in func.attr:
                self._attribute(func)
            if func.attr not in METHOD_NAMES:
                hint = "To sort a list, use sorted(x) or sorted(x, key=lambda r: ...). " if func.attr == "sort" else ""
                self.refuse(node, f"method {func.attr}", f"the method `.{func.attr}()`",
                            hint + "Only these methods can be called: "
                            + ", ".join(f".{m}()" for m in sorted(METHOD_NAMES)) + ".")
            name = func.attr
            keywords, most = _METHOD_SIGNATURES[name]
            self.expression(func.value)
        elif isinstance(func, ast.Name):
            name = func.id
            self._name(func, called=True)
            if name in self.tools:
                keywords, most = tuple(self.tools[name]), len(self.tools[name])
            elif name in BUILTINS:
                keywords, most = _BUILTIN_SIGNATURES[name]
            elif name in self.functions:
                self._function_call(node, name)
                keywords, most = (), None
            else:
                self.refuse(node, f"call of {name}", f"calling `{name}`", "Only tools, built-ins, methods and "
                            "functions the program defines can be called.")
        else:
            self.refuse(node, "call", "calling something other than a tool, a built-in or a method")
        if most is not None and len(node.args) > most:
            self.refuse(node, f"too many arguments to {name}", f"giving `{name}` {len(node.args)} values")
        for argument in node.args:
            self.expression(argument)
        for keyword in node.keywords:
            if keyword.arg is None:
                self.refuse(node, "star **", "`**` unpacking")
            if name == "print":
                self.refuse(node, "print with keywords", f"`print(..., {keyword.arg}=...)`")
            if keyword.arg not in keywords:
                self.refuse(node, f"argument {keyword.arg} to {name}", f"the argument `{keyword.arg}=` to `{name}`",
                            f"`{name}` takes " + (", ".join(f"{k}=" for k in keywords) or "no keyword arguments") + ".")
            if keyword.arg == "key" and isinstance(func, ast.Name) and name in _KEYED:
                self._key(keyword.value)
            else:
                self.expression(keyword.value)

    def _function_call(self, node: ast.Call, name: str) -> None:
        parameters = self.functions[name]
        if any(isinstance(argument, ast.Starred) for argument in node.args) \
                or any(keyword.arg is None for keyword in node.keywords):
            return  # `*` and `**` are refused as themselves by the checks after this one
        for keyword in node.keywords:
            if keyword.arg is not None:
                self.refuse(node, f"argument {keyword.arg} to {name}", f"the argument `{keyword.arg}=` to `{name}`",
                            f"Give `{name}` its values in order, as in {name}({', '.join(parameters)}).")
        if len(node.args) != len(parameters):
            takes = (f"{len(parameters)} value{'s' if len(parameters) != 1 else ''}: {', '.join(parameters)}"
                     if parameters else "no values")
            given = f"{len(node.args)} value{'s' if len(node.args) != 1 else ''}"
            self.refuse(node, f"wrong number of values to {name}", f"giving `{name}` {given}",
                        f"{name} takes {takes}.")

    def _key(self, node: ast.expr) -> None:
        if not isinstance(node, ast.Lambda):
            self.refuse(node, "key=", "a key= that is not a lambda")
        arguments = node.args
        if (len(arguments.args) != 1 or arguments.posonlyargs or arguments.vararg or arguments.kwonlyargs
                or arguments.kwarg or arguments.defaults):
            self.refuse(node, "lambda with other than one argument", "a lambda with other than one argument",
                        "A key= lambda takes one value, as in key=lambda r: r[\"loss\"].")
        self._own_name(node, arguments.args[0].arg)
        self.expression(node.body)


# --- running a checked program ------------------------------------------------------------

def _defined(tree: ast.Module) -> frozenset[str]:
    """The names of the functions a checked program defines (each at its top level)."""
    return frozenset(node.name for node in tree.body if isinstance(node, ast.FunctionDef))


def _only_defines(tree: ast.Module) -> list[str]:
    """The functions a checked program defines, in order, when its top level does nothing else; else [].

    Nothing else means only `pass` or a bare constant (a docstring) beside the `def`
    statements: then no statement could call a function, call a tool or print."""
    names = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names.append(node.name)
        elif not (isinstance(node, ast.Pass) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))):
            return []
    return names


def _not_called_message(tree: ast.Module, names: list[str]) -> str:
    """What the model is told about a program of functions alone: what it defined, that nothing ran, what to do."""
    takes = {node.name: bool(node.args.args) for node in tree.body if isinstance(node, ast.FunctionDef)}
    shown = [f"`{name}(...)`" if takes[name] else f"`{name}()`" for name in names]
    if len(shown) == 1:
        return (f"the program defines {shown[0]} but never calls it, so nothing ran and nothing was printed. "
                f"Call {shown[0]} at the top level, or write its statements at the top level, outside any function.")
    if len(shown) > 5:
        # Many functions: name the first five, so the message stays short and plain.
        listed = f"{len(shown)} functions ({', '.join(shown[:5])} and {len(shown) - 5} more)"
    else:
        listed = ", ".join(shown[:-1]) + f" and {shown[-1]}"
    return (f"the program defines {listed} but calls {'neither' if len(shown) == 2 else 'none'} of them, so nothing "
            "ran and nothing was printed. Call the one that does the work at the top level, or write the statements "
            "at the top level, outside any function.")


def _depth(node: ast.FunctionDef) -> int:
    """How many levels of the parse tree a function's body nests, measured without recursion."""
    deepest = 0
    stack = [(child, 1) for child in node.body]
    while stack:
        part, depth = stack.pop()
        deepest = max(deepest, depth)
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(part))
    return deepest


def _own_names(node: ast.FunctionDef) -> frozenset[str]:
    """A function's own names, as Python decides them: its parameters and every name its statements assign."""
    names = {argument.arg for argument in node.args.args}
    statements: list[ast.stmt] = list(node.body)
    while statements:
        statement = statements.pop()
        targets: list[ast.expr] = []
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AugAssign):
            targets = [statement.target]
        elif isinstance(statement, ast.For):
            targets = [statement.target]
            statements.extend(statement.body)
        elif isinstance(statement, ast.If):
            statements.extend(statement.body + statement.orelse)
        for target in targets:
            names.update(part.id for part in ast.walk(target)
                         if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store))
    return frozenset(names)


class _Machine:
    """Runs a checked tree. Every value it holds is plain data the program made or a tool returned."""

    def __init__(self, tools: Mapping[str, Sequence[str]], call: Callable[[str, dict], object], limits: Limits,
                 clock: Callable[[], float], defined: frozenset[str] = frozenset()) -> None:
        self.tools, self.call, self.limits, self.clock = tools, call, limits, clock
        self.deadline = clock() + limits.wall_seconds
        # scopes[0] is the program's top level. A call adds its own scope at `frame`; a
        # comprehension or a key= lambda adds one above that while it runs.
        self.scopes: list[dict[str, object]] = [{}]
        self.frame = 0
        self.frame_names: frozenset[str] = frozenset()
        # Calls under way, and how deep their bodies nest together: the walker recurses once
        # or a few times per level, so this bounds Python's own stack below its limit.
        self.depth = self.nesting = 0
        self.defined = defined
        self.functions: dict[str, tuple[ast.FunctionDef, frozenset[str], int]] = {}
        self.printed: list[str] = []
        self.output = 0
        self.steps = self.calls = self.made = 0
        self.line = 0
        # [excerpt: code_mode_walk]
        # The only node types the walker runs. A type missing here was refused by the check.
        self.statements = {
            ast.Expr: lambda node: self.evaluate(node.value),
            ast.Assign: self._assign, ast.AugAssign: self._augmented, ast.For: self._for, ast.If: self._if,
            ast.Break: self._break, ast.Continue: self._continue, ast.Pass: lambda node: None,
            ast.FunctionDef: self._define, ast.Return: self._return,
        }
        self.expressions = {
            ast.Constant: self._constant, ast.Name: self._name, ast.List: self._list, ast.Tuple: self._tuple,
            ast.Dict: self._dict, ast.BinOp: self._binop, ast.UnaryOp: self._unary, ast.BoolOp: self._boolop,
            ast.Compare: self._compare, ast.Call: self._call, ast.Subscript: self._subscript,
            ast.JoinedStr: self._fstring, ast.ListComp: self._comprehension,
        }
        self.builtins = {
            "print": self._print, "len": self._len, "min": self._extreme, "max": self._extreme, "sum": self._sum,
            "sorted": self._sorted, "round": self._round, "abs": self._abs, "str": self._str, "int": self._int,
            "float": self._float, "range": self._range, "enumerate": self._enumerate, "list": self._list_of,
            "dict": self._dict_of,
        }

    def tick(self, line: int) -> None:
        """One step: counted, and the clock checked, before every node the walker runs."""
        self.line = line
        self.steps += 1
        if self.steps > self.limits.steps:
            raise self.limit("steps")
        if self.clock() > self.deadline:
            raise self.limit("wall")

    def block(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            self.tick(statement.lineno)
            self.statements[type(statement)](statement)

    def evaluate(self, node: ast.expr) -> object:
        self.tick(node.lineno)
        return self.expressions[type(node)](node)
    # [/excerpt: code_mode_walk]

    # endings and guards

    def finish(self, ending: _Ending) -> _Ending:
        ending.printed, ending.steps, ending.calls = "".join(self.printed), self.steps, self.calls
        return ending

    def limit(self, name: str) -> LimitReached:
        return LimitReached(name, limit_message(name, self.limits, self.line), self.line)

    def error(self, text: str) -> ProgramError:
        return ProgramError(self.line, f"line {self.line}: {text}")

    def count(self, made: int) -> None:
        self.made += made
        if self.made > self.limits.values_made:
            raise self.limit("values_made")

    def sized(self, kind: type, size: int) -> None:
        """Refuse a string or container of `size` before it is made, then count it."""
        if kind is str:
            if size > self.limits.string_chars:
                raise self.limit("string_size")
        elif size > self.limits.list_items:
            raise self.limit("list_size")
        self.count(size)

    def number(self, value: object) -> object:
        if type(value) is int and not -self.limits.integer_bound < value < self.limits.integer_bound:
            raise self.limit("integer_size")
        if type(value) is complex:
            raise self.error("the result would be a complex number, which the lab's interpreter does not use")
        return value

    def nested(self, *values: object) -> None:
        """Refuse a value nested deeper than the limit, or holding itself, before Python's own code walks it."""
        most = self.limits.value_nesting
        seen: dict[int, int] = {}
        most_items = self.limits.value_items
        walked = 0
        stack = [(value, 1) for value in values]
        while stack:
            value, depth = stack.pop()
            kind = type(value)
            if kind is not list and kind is not tuple and kind is not dict:
                continue
            if depth > most:
                raise self.limit("value_nesting")
            if seen.get(id(value), 0) >= depth:
                continue
            seen[id(value)] = depth
            # Each part walked is a different path into the value, so this never exceeds its size below.
            walked += len(value) * (2 if kind is dict else 1)
            if walked > most_items:
                raise self.limit("value_size")
            if kind is dict:
                stack.extend((part, depth + 1) for pair in value.items() for part in pair)
            else:
                stack.extend((item, depth + 1) for item in value)
        # Python's own comparison and hashing walk a shared part each time it appears, so a
        # value made of a few lists that hold each other many times over would take years.
        # Its size counted that way is found here, once per shared part, from the bottom up.
        sizes: dict[int, int] = {}
        pending: list[tuple[object, bool]] = [(value, False) for value in values]
        while pending:
            value, ready = pending.pop()
            kind = type(value)
            if (kind is not list and kind is not tuple and kind is not dict) or (not ready and id(value) in sizes):
                continue
            parts = [part for pair in value.items() for part in pair] if kind is dict else value
            if ready:
                size = 1 + sum(sizes.get(id(part), 1) for part in parts)
                if size > most_items:
                    raise self.limit("value_size")
                sizes[id(value)] = size
            else:
                pending.append((value, True))
                pending.extend((part, False) for part in parts)
        if sum(sizes.get(id(value), 1) for value in values) > most_items:
            raise self.limit("value_size")

    def text(self, value: object, *, budget: int, limit: str, plain: bool = True) -> str:
        """The value as print and str show it, made by this module, refused once it passes `budget` characters."""
        parts: list[str] = []
        size = 0
        most = self.limits.value_nesting

        def put(piece: str) -> None:
            nonlocal size
            size += len(piece)
            if size > budget:
                raise self.limit(limit)
            parts.append(piece)

        def walk(item: object, depth: int, plain: bool) -> None:
            kind = type(item)
            if kind is str:
                put(item if plain else repr(item))
            elif item is None or kind in _NUMBERS or kind is range:
                put(repr(item))
            elif kind in (list, tuple, dict):
                if depth > most:
                    raise self.limit("value_nesting")
                opening, closing = {list: "[]", tuple: "()", dict: "{}"}[kind]
                put(opening)
                pairs = item.items() if kind is dict else ((None, x) for x in item)
                for index, (key, element) in enumerate(pairs):
                    if index:
                        put(", ")
                    if kind is dict:
                        walk(key, depth + 1, False)
                        put(": ")
                    walk(element, depth + 1, False)
                if kind is tuple and len(item) == 1:
                    put(",")
                put(closing)
            else:
                raise self.error("this value cannot be shown")

        walk(value, 1, plain)
        result = "".join(parts)
        self.count(len(result))
        return result

    def key(self, value: object) -> object:
        """A value usable as a dict key: a string, a number, True, False, None or a tuple of those."""
        kind = type(value)
        if kind is tuple:
            self.nested(value)
            for item in value:
                self.key(item)
        elif not (value is None or kind is str or kind in _NUMBERS):
            raise self.error(f"a dict key must be a string, a number, True, False, None or a tuple of those, "
                             f"not a {_TYPE_NAMES.get(kind, kind.__name__)}")
        return value

    def items(self, value: object, what: str, *, lazy_range: bool = False) -> Sequence[object]:
        """The items of a list, tuple, range or dict (its keys), as a new list (a range may stay lazy)."""
        kind = type(value)
        if kind is range:
            if lazy_range:
                return value
            self.sized(list, len(value))
            return list(value)
        if kind is list or kind is tuple or kind is dict:
            self.count(len(value))
            return list(value)
        raise self.error(f"{what} can go over a list, a tuple, a range or a dict's keys, not a "
                         f"{_TYPE_NAMES.get(kind, kind.__name__)}")

    # statements

    def _assign(self, node: ast.Assign) -> None:
        value = self.evaluate(node.value)
        for target in node.targets:
            self.store(target, value)

    def store(self, target: ast.expr, value: object) -> None:
        if isinstance(target, ast.Name):
            self.scopes[-1][target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if type(value) not in (list, tuple):
                raise self.error(f"cannot unpack a {_TYPE_NAMES.get(type(value), 'value')} into names")
            if len(value) != len(target.elts):
                raise self.error(f"cannot unpack {len(value)} values into {len(target.elts)} names")
            for element, item in zip(target.elts, value):
                self.store(element, item)
        else:  # a subscript: the check allows nothing else
            self.set_item(self.evaluate(target.value), self.evaluate(target.slice), value)

    def _augmented(self, node: ast.AugAssign) -> None:
        target = node.target
        if isinstance(target, ast.Name):
            current = self.lookup(target.id)
            self.store(target, self.operate(node.op, current, self.evaluate(node.value)))
        else:
            container, key = self.evaluate(target.value), self.evaluate(target.slice)
            current = self.get_item(container, key)
            self.set_item(container, key, self.operate(node.op, current, self.evaluate(node.value)))

    def _for(self, node: ast.For) -> None:
        for item in self.items(self.evaluate(node.iter), "for", lazy_range=True):
            self.tick(node.lineno)
            self.store(node.target, item)
            try:
                self.block(node.body)
            except _Break:
                break
            except _Continue:
                continue

    def _if(self, node: ast.If) -> None:
        self.block(node.body if self.evaluate(node.test) else node.orelse)

    def _break(self, node: ast.Break) -> None:
        raise _Break

    def _continue(self, node: ast.Continue) -> None:
        raise _Continue

    def _define(self, node: ast.FunctionDef) -> None:
        self.functions[node.name] = (node, _own_names(node), _depth(node))

    def _return(self, node: ast.Return) -> None:
        raise _Return(None if node.value is None else self.evaluate(node.value))

    # expressions

    def _constant(self, node: ast.Constant) -> object:
        return self.number(node.value)

    def lookup(self, name: str) -> object:
        scopes = self.scopes
        for index in range(len(scopes) - 1, self.frame - 1, -1):
            if name in scopes[index]:
                return scopes[index][name]
        # Inside a function, a name it does not assign is read from the top level, as in Python;
        # the scopes of the calls below it are never seen.
        if self.frame and name not in self.frame_names and name in scopes[0]:
            return scopes[0][name]
        raise self.error(f"{name} is used before it is given a value")

    def _name(self, node: ast.Name) -> object:
        return self.lookup(node.id)

    def _list(self, node: ast.List) -> list:
        self.sized(list, len(node.elts))
        return [self.evaluate(element) for element in node.elts]

    def _tuple(self, node: ast.Tuple) -> tuple:
        self.sized(tuple, len(node.elts))
        return tuple(self.evaluate(element) for element in node.elts)

    def _dict(self, node: ast.Dict) -> dict:
        self.sized(dict, len(node.keys))
        result: dict = {}
        for key, value in zip(node.keys, node.values):
            result[self.key(self.evaluate(key))] = self.evaluate(value)
        return result

    def _binop(self, node: ast.BinOp) -> object:
        return self.operate(node.op, self.evaluate(node.left), self.evaluate(node.right))

    def operate(self, op: ast.operator, a: object, b: object) -> object:
        ta, tb = type(a), type(b)
        numbers = ta in _NUMBERS and tb in _NUMBERS
        try:
            if isinstance(op, ast.Add):
                if numbers:
                    return self.number(a + b)
                if ta is tb and ta in (str, list, tuple):
                    self.sized(ta, len(a) + len(b))
                    return a + b
            elif isinstance(op, ast.Mult):
                if numbers:
                    return self.number(a * b)
                for sequence, times in ((a, b), (b, a)):
                    if type(sequence) in (str, list, tuple) and type(times) in (int, bool):
                        self.sized(type(sequence), len(sequence) * max(int(times), 0))
                        return sequence * times
            elif isinstance(op, ast.Mod) and ta is str:
                raise self.error("% after a string formats text, which the lab's interpreter does not do; "
                                 "use an f-string")
            elif isinstance(op, ast.Pow) and numbers:
                if ta in (int, bool) and tb in (int, bool) and b >= 0 and abs(a) > 1 \
                        and (abs(a).bit_length() - 1) * b >= 60:
                    raise self.limit("integer_size")
                return self.number(a ** b)
            elif numbers:
                if isinstance(op, ast.Sub):
                    return self.number(a - b)
                if isinstance(op, ast.Div):
                    return self.number(a / b)
                if isinstance(op, ast.FloorDiv):
                    return self.number(a // b)
                if isinstance(op, ast.Mod):
                    return self.number(a % b)
        except ZeroDivisionError:
            raise self.error("division by zero") from None
        except OverflowError:
            raise self.error("the number is too large for a float") from None
        symbol = _OPERATORS[type(op).__name__]
        raise self.error(f"{symbol} cannot combine a {_TYPE_NAMES.get(ta, 'value')} and a "
                         f"{_TYPE_NAMES.get(tb, 'value')}")

    def _unary(self, node: ast.UnaryOp) -> object:
        value = self.evaluate(node.operand)
        if isinstance(node.op, ast.Not):
            return not value
        if type(value) not in _NUMBERS:
            raise self.error(f"a sign needs a number, not a {_TYPE_NAMES.get(type(value), 'value')}")
        return self.number(-value if isinstance(node.op, ast.USub) else +value)

    def _boolop(self, node: ast.BoolOp) -> object:
        value: object = None
        for part in node.values:
            value = self.evaluate(part)
            if isinstance(node.op, ast.And) != bool(value):
                return value
        return value

    def _compare(self, node: ast.Compare) -> bool:
        left = self.evaluate(node.left)
        for op, part in zip(node.ops, node.comparators):
            right = self.evaluate(part)
            if not self.comparison(op, left, right):
                return False
            left = right
        return True

    def comparison(self, op: ast.cmpop, a: object, b: object) -> bool:
        if isinstance(op, (ast.Is, ast.IsNot)):
            return (a is b) == isinstance(op, ast.Is)
        if isinstance(op, (ast.In, ast.NotIn)):
            kind = type(b)
            if kind is dict:
                found = self.key(a) in b
            elif kind is str:
                if type(a) is not str:
                    raise self.error(f"in a string needs a string on its left, not a "
                                     f"{_TYPE_NAMES.get(type(a), 'value')}")
                found = a in b
            elif kind is range:
                # Python would walk the whole range to look for anything but a whole number.
                if type(a) is float and a.is_integer():
                    a = int(a)
                found = type(a) in (int, bool) and a in b
            elif kind in (list, tuple):
                self.nested(a, b)
                found = a in b
            else:
                raise self.error(f"in needs a list, a tuple, a dict, a string or a range on its right, not a "
                                 f"{_TYPE_NAMES.get(kind, 'value')}")
            return found == isinstance(op, ast.In)
        self.nested(a, b)
        try:
            if isinstance(op, ast.Eq):
                return a == b
            if isinstance(op, ast.NotEq):
                return a != b
            if isinstance(op, ast.Lt):
                return a < b
            if isinstance(op, ast.LtE):
                return a <= b
            if isinstance(op, ast.Gt):
                return a > b
            return a >= b
        except TypeError:
            raise self.error(f"cannot compare a {_TYPE_NAMES.get(type(a), 'value')} with a "
                             f"{_TYPE_NAMES.get(type(b), 'value')}") from None

    def _subscript(self, node: ast.Subscript) -> object:
        container = self.evaluate(node.value)
        if isinstance(node.slice, ast.Slice):
            bounds = [None if part is None else self.evaluate(part)
                      for part in (node.slice.lower, node.slice.upper, node.slice.step)]
            if any(bound is not None and type(bound) not in (int, bool) for bound in bounds):
                raise self.error("slice bounds must be whole numbers")
            if bounds[2] == 0:
                raise self.error("a slice step cannot be 0")
            if type(container) not in (list, tuple, str, range):
                raise self.error(f"a {_TYPE_NAMES.get(type(container), 'value')} cannot be sliced")
            result = container[slice(*bounds)]
            self.count(len(result))
            return result
        return self.get_item(container, self.evaluate(node.slice))

    def get_item(self, container: object, key: object) -> object:
        kind = type(container)
        if kind is dict:
            if self.key(key) not in container:
                shown = self.text(key, budget=10 ** 6, limit="string_size", plain=False)
                raise self.error(f"no key {shown[:200]} in the dict")
            return container[key]
        if kind in (list, tuple, str, range):
            if type(key) not in (int, bool):
                raise self.error(f"a {_TYPE_NAMES[kind]} index must be a whole number")
            if not -len(container) <= key < len(container):
                raise self.error(f"index {key} is out of range for a {_TYPE_NAMES[kind]} of {len(container)} items")
            return container[key]
        raise self.error(f"a {_TYPE_NAMES.get(kind, 'value')} cannot be indexed")

    def set_item(self, container: object, key: object, value: object) -> None:
        kind = type(container)
        if kind is list:
            if type(key) not in (int, bool) or not -len(container) <= key < len(container):
                raise self.error("a list index to set must be a whole number inside the list")
            container[key] = value
        elif kind is dict:
            key = self.key(key)
            if key not in container:
                self.sized(dict, len(container) + 1)
            container[key] = value
        else:
            raise self.error(f"a {_TYPE_NAMES.get(kind, 'value')} cannot be changed by index")

    def _fstring(self, node: ast.JoinedStr) -> str:
        parts: list[str] = []
        size = 0
        for value in node.values:
            if isinstance(value, ast.Constant):
                piece = value.value
            else:
                item = self.evaluate(value.value)
                spec = "".join(part.value for part in value.format_spec.values) if value.format_spec else ""
                if spec:
                    if type(item) not in (int, float, bool, str):
                        raise self.error("a format spec needs a number or a string")
                    if value.conversion in (114, 115):  # !r or !s: the text is made first, then formatted
                        item = self.text(item, budget=self.limits.string_chars, limit="string_size",
                                         plain=value.conversion == 115)
                    try:
                        piece = format(item, spec)
                    except (ValueError, OverflowError):
                        raise self.error(f"the format spec {spec!r} does not suit a "
                                         f"{_TYPE_NAMES[type(item)]}") from None
                else:
                    piece = self.text(item, budget=self.limits.string_chars, limit="string_size",
                                      plain=value.conversion != 114)
            size += len(piece)
            self.sized(str, size)
            parts.append(piece)
        return "".join(parts)

    def _comprehension(self, node: ast.ListComp) -> list:
        generator = node.generators[0]
        source = self.items(self.evaluate(generator.iter), "a list comprehension", lazy_range=True)
        result: list = []
        self.scopes.append({})
        try:
            for item in source:
                self.tick(node.lineno)
                self.store(generator.target, item)
                if generator.ifs and not self.evaluate(generator.ifs[0]):
                    continue
                value = self.evaluate(node.elt)
                self.sized(list, len(result) + 1)
                result.append(value)
        finally:
            self.scopes.pop()
        return result

    def apply(self, function: ast.Lambda, value: object) -> object:
        self.scopes.append({function.args.args[0].arg: value})
        try:
            return self.evaluate(function.body)
        finally:
            self.scopes.pop()

    # calls

    def _call(self, node: ast.Call) -> object:
        func = node.func
        line = node.lineno
        if isinstance(func, ast.Attribute):
            owner = self.evaluate(func.value)
            arguments = [self.evaluate(argument) for argument in node.args]
            keywords = {keyword.arg: self.evaluate(keyword.value) for keyword in node.keywords}
            self.line = line
            return self.method(owner, func.attr, arguments, keywords)
        name = func.id
        key = None
        arguments = [self.evaluate(argument) for argument in node.args]
        keywords: dict[str, object] = {}
        for keyword in node.keywords:
            if keyword.arg == "key" and name in _KEYED:
                key = keyword.value
            else:
                keywords[keyword.arg] = self.evaluate(keyword.value)
        self.line = line
        if name in self.defined:
            return self.function(name, arguments)
        if name in self.tools:
            return self.tool(name, arguments, keywords)
        return self.builtins[name](name, arguments, keywords, key)

    def function(self, name: str, arguments: list) -> object:
        """Run one call of the program's own function; the check made sure the values fit its parameters."""
        line = self.line
        if name not in self.functions:
            raise self.error(f"{name}() is called before its def has run")
        if self.depth >= self.limits.call_depth:
            raise self.limit("call_depth")
        node, own, nests = self.functions[name]
        if self.nesting + nests > self.limits.call_nesting:
            raise self.limit("call_nesting")
        outer = self.frame, self.frame_names
        self.scopes.append(dict(zip([argument.arg for argument in node.args.args], arguments)))
        self.frame, self.frame_names = len(self.scopes) - 1, own
        self.depth += 1
        self.nesting += nests
        try:
            self.block(node.body)
            value = None
        except _Return as returned:
            value = returned.value
        finally:
            self.depth -= 1
            self.nesting -= nests
            del self.scopes[self.frame:]
            self.frame, self.frame_names = outer
        self.line = line
        return value

    def tool(self, name: str, arguments: list, keywords: dict) -> object:
        parameters = list(self.tools[name])
        if len(arguments) > len(parameters):
            raise self.error(f"{name} takes at most {len(parameters)} values")
        given = dict(zip(parameters, arguments))
        for keyword, value in keywords.items():
            if keyword in given:
                raise self.error(f"{name} was given {keyword} twice")
            given[keyword] = value
        budget = [ARGUMENT_UNITS]
        plain = {key: self.plain(value, 1, budget) for key, value in given.items()}
        if self.calls >= self.limits.tool_calls:
            raise self.limit("tool_calls")
        self.calls += 1
        line = self.line
        try:
            result = self.call(name, plain)
        except ToolFailed as failure:
            raise self.error(f"the tool {name} failed: {str(failure.message)[:500]}") from None
        except _Ending:
            raise
        except BaseException as error:
            raise _CallerError(error) from None
        self.line = line
        if self.clock() > self.deadline:
            raise self.limit("wall")
        return self.from_host(result, 1)

    def plain(self, value: object, depth: int, budget: list[int]) -> object:
        """A copy of a value as plain JSON data for a tool, or the reason it cannot be one."""
        kind = type(value)
        budget[0] -= len(value) if kind in (str, list, tuple, dict) else 1
        if budget[0] < 0:
            raise self.limit("argument_size")
        if value is None or kind in (bool, int, str):
            return value
        if kind is float:
            if value != value or value in (float("inf"), float("-inf")):
                raise self.error("a tool cannot be given a number that is not finite")
            return value
        if kind in (list, tuple, dict) and depth > self.limits.value_nesting:
            raise self.limit("value_nesting")
        if kind is list or kind is tuple:
            return [self.plain(item, depth + 1, budget) for item in value]
        if kind is dict:
            if not all(type(key) is str for key in value):
                raise self.error("a dict given to a tool must have string keys")
            return {key: self.plain(item, depth + 1, budget) for key, item in value.items()}
        raise self.error(f"a tool can be given only plain data, not a {_TYPE_NAMES.get(kind, 'value')}")

    def from_host(self, value: object, depth: int) -> object:
        """A checked copy of a tool's result: plain data inside the program's limits, or the program ends."""
        kind = type(value)
        if value is None or kind is bool or kind is float:
            return value
        if kind is int:
            return self.number(value)
        if kind is str:
            self.sized(str, len(value))
            return value
        if kind is list or kind is dict:
            if depth > self.limits.value_nesting:
                raise self.limit("value_nesting")
            self.sized(kind, len(value))
            if kind is list:
                return [self.from_host(item, depth + 1) for item in value]
            if all(type(key) is str for key in value):
                return {key: self.from_host(item, depth + 1) for key, item in value.items()}
        raise self.error("the tool's result was not plain data")

    def method(self, owner: object, name: str, arguments: list, keywords: dict) -> object:
        kind = type(owner)
        if name not in METHODS.get(kind, ()):
            raise self.error(f".{name}() is not a method of a {_TYPE_NAMES.get(kind, 'value')} here")
        count = len(arguments)
        if name == "get":
            if count not in (1, 2):
                raise self.error(".get() takes a key and, if you like, a default")
            key = self.key(arguments[0])
            return owner[key] if key in owner else (arguments[1] if count == 2 else None)
        if name in ("items", "keys", "values"):
            self.count(len(owner) * (_PAIR_UNITS if name == "items" else 1))
            if name == "items":
                return list(owner.items())
            return list(owner.keys()) if name == "keys" else list(owner.values())
        if name == "append":
            if count != 1:
                raise self.error(".append() takes one value")
            self.sized(list, len(owner) + 1)
            owner.append(arguments[0])
            return None
        if name == "join":
            if count != 1:
                raise self.error(".join() takes one list of strings")
            parts = self.items(arguments[0], ".join()")
            if not all(type(part) is str for part in parts):
                raise self.error(".join() needs a list of strings")
            self.sized(str, sum(len(part) for part in parts) + len(owner) * max(len(parts) - 1, 0))
            return owner.join(parts)
        if name in ("lower", "upper"):
            result = owner.lower() if name == "lower" else owner.upper()
            self.sized(str, len(result))
            return result
        if name == "startswith":
            prefix = arguments[0] if count == 1 else None
            if not (type(prefix) is str or (type(prefix) is tuple and all(type(p) is str for p in prefix))):
                raise self.error(".startswith() takes a string or a tuple of strings")
            return owner.startswith(prefix)
        # split
        separator = keywords.get("sep", arguments[0] if count >= 1 else None)
        most = keywords.get("maxsplit", arguments[1] if count >= 2 else -1)
        if not (separator is None or (type(separator) is str and separator)) or type(most) not in (int, bool):
            raise self.error(".split() takes a non-empty string to split on and a whole number")
        result = owner.split(separator, most)
        self.sized(list, len(result))
        return result

    # built-ins

    def _print(self, name: str, arguments: list, keywords: dict, key: object) -> None:
        budget = self.limits.output_chars - self.output
        pieces = []
        for argument in arguments:
            pieces.append(self.text(argument, budget=budget, limit="output"))
            budget -= len(pieces[-1]) + 1
        line = " ".join(pieces) + "\n"
        if self.output + len(line) > self.limits.output_chars:
            raise self.limit("output")
        self.output += len(line)
        self.printed.append(line)

    def _len(self, name: str, arguments: list, keywords: dict, key: object) -> int:
        if len(arguments) != 1 or type(arguments[0]) not in (list, tuple, str, dict, range):
            raise self.error("len() takes one list, tuple, string, dict or range")
        return len(arguments[0])

    def ordered(self, name: str, items: list, key: ast.Lambda | None) -> list:
        keys = [self.apply(key, item) for item in items] if key is not None else items
        self.nested(keys)
        return keys

    def _extreme(self, name: str, arguments: list, keywords: dict, key: ast.Lambda | None) -> object:
        if len(arguments) == 1:
            items = list(self.items(arguments[0], f"{name}()"))
        elif len(arguments) > 1:
            if "default" in keywords:
                raise self.error(f"{name}() takes default= only with one list")
            items = arguments
        else:
            raise self.error(f"{name}() needs at least one value")
        if not items:
            if "default" in keywords:
                return keywords["default"]
            raise self.error(f"{name}() of an empty list has no answer; give default=")
        keys = self.ordered(name, items, key)
        try:
            index = (min if name == "min" else max)(range(len(items)), key=keys.__getitem__)
        except TypeError:
            raise self.error(f"{name}() cannot compare these values") from None
        return items[index]

    def _sorted(self, name: str, arguments: list, keywords: dict, key: ast.Lambda | None) -> list:
        if len(arguments) != 1:
            raise self.error("sorted() takes one list")
        items = list(self.items(arguments[0], "sorted()"))
        reverse = keywords.get("reverse", False)
        if type(reverse) is not bool:
            raise self.error("sorted()'s reverse= must be True or False")
        keys = self.ordered(name, items, key)
        try:
            order = sorted(range(len(items)), key=keys.__getitem__, reverse=reverse)
        except TypeError:
            raise self.error("sorted() cannot compare these values") from None
        self.count(len(items))
        return [items[index] for index in order]

    def _sum(self, name: str, arguments: list, keywords: dict, key: object) -> object:
        if not arguments:
            raise self.error("sum() takes a list of numbers")
        total = arguments[1] if len(arguments) == 2 else 0
        items = self.items(arguments[0], "sum()")
        if type(total) not in _NUMBERS:
            raise self.error("sum() adds numbers only")
        for item in items:
            if type(item) not in _NUMBERS:
                raise self.error("sum() adds numbers only")
            total = self.number(total + item)
        return total

    def _round(self, name: str, arguments: list, keywords: dict, key: object) -> object:
        if not arguments or ("ndigits" in keywords and len(arguments) > 1):
            raise self.error("round() takes a number and, if you like, a number of digits")
        value = arguments[0]
        digits = keywords.get("ndigits", arguments[1] if len(arguments) > 1 else None)
        if type(value) not in _NUMBERS:
            raise self.error("round() needs a number")
        if digits is not None and (type(digits) not in (int, bool) or not -20 <= digits <= 20):
            raise self.error("round()'s digits must be a whole number from -20 to 20")
        try:
            return self.number(round(value) if digits is None else round(value, digits))
        except (OverflowError, ValueError):
            raise self.error("round() cannot round a number that is not finite") from None

    def _abs(self, name: str, arguments: list, keywords: dict, key: object) -> object:
        if len(arguments) != 1 or type(arguments[0]) not in _NUMBERS:
            raise self.error("abs() takes one number")
        return self.number(abs(arguments[0]))

    def _str(self, name: str, arguments: list, keywords: dict, key: object) -> str:
        if not arguments:
            return ""
        return self.text(arguments[0], budget=self.limits.string_chars, limit="string_size")

    def _int(self, name: str, arguments: list, keywords: dict, key: object) -> int:
        if not arguments:
            return 0
        value = arguments[0]
        kind = type(value)
        try:
            if kind in (int, bool):
                return int(value)
            if kind is float:
                return self.number(int(value))
            if kind is str and len(value) <= 40:
                return self.number(int(value))
        except (OverflowError, ValueError):
            pass
        shown = repr(value[:40]) + ("..." if len(value) > 40 else "") if kind is str else "this"
        raise self.error(f"int() cannot make a whole number from {shown}")

    def _float(self, name: str, arguments: list, keywords: dict, key: object) -> float:
        if not arguments:
            return 0.0
        value = arguments[0]
        try:
            if type(value) in _NUMBERS:
                return float(value)
            if type(value) is str and len(value) <= 40:
                return float(value)
        except (OverflowError, ValueError):
            pass
        raise self.error("float() cannot make a number from this")

    def _range(self, name: str, arguments: list, keywords: dict, key: object) -> range:
        if not 1 <= len(arguments) <= 3 or not all(type(a) in (int, bool) for a in arguments):
            raise self.error("range() takes one to three whole numbers")
        if len(arguments) == 3 and arguments[2] == 0:
            raise self.error("range()'s step cannot be 0")
        return range(*arguments)

    def _enumerate(self, name: str, arguments: list, keywords: dict, key: object) -> list:
        if not arguments:
            raise self.error("enumerate() takes a list")
        start = keywords.get("start", arguments[1] if len(arguments) > 1 else 0)
        if type(start) not in (int, bool):
            raise self.error("enumerate()'s start must be a whole number")
        items = self.items(arguments[0], "enumerate()")
        self.count(len(items) * _PAIR_UNITS)
        return [(self.number(start + index), item) for index, item in enumerate(items)]

    def _list_of(self, name: str, arguments: list, keywords: dict, key: object) -> list:
        return list(self.items(arguments[0], "list()")) if arguments else []

    def _dict_of(self, name: str, arguments: list, keywords: dict, key: object) -> dict:
        if not arguments:
            return {}
        source = arguments[0]
        if type(source) is dict:
            self.count(len(source) * _ENTRY_UNITS)
            return dict(source)
        result: dict = {}
        for pair in self.items(source, "dict()"):
            if type(pair) not in (list, tuple) or len(pair) != 2:
                raise self.error("dict() takes a dict or a list of pairs")
            result[self.key(pair[0])] = pair[1]
        self.sized(dict, len(result))
        self.count(len(result) * (_ENTRY_UNITS - 1))
        return result
