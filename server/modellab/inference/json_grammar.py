"""A JSON recogniser, one character at a time: the grammar this lesson forces JSON with.

To force a model to write JSON, something has to answer, after every character, "could
this still become a valid document?" This module answers it with a small machine. It
holds a *state* (where it is: inside a key, after a colon, halfway through `true`) and a
*stack* of the containers still open (`{` or `[`). `feed(state, character)` gives the
next state, or `DEAD` if no valid document starts with the text so far. `complete(state)`
says whether the text is a whole document. Because the machine looks only at the state
and the stack, never back at the text, checking the next character costs the same
however long the reply has grown. That is what a pushdown machine is: a finite set of
states plus a stack.

Two grammars share that interface:

- `ObjectGrammar`, "any JSON object": objects, arrays, strings (with every escape JSON
  has, `\\uXXXX` included), numbers in JSON's form (no leading zero, no bare minus, an
  optional fraction and exponent), `true`, `false` and `null`, at most `MAX_DEPTH`
  containers deep, and one optional space after each `:` and `,` and nowhere else.
- `ShapeGrammar`, "a record of this shape": the keys fixed, in order; each value text
  (printable ASCII without `"` or `\\`, at most `MAX_TEXT` characters), a whole number
  (an optional minus, no leading zero, at most `MAX_DIGITS` digits) or `true`/`false`;
  no spaces at all.

Both accept an object only at the top level: a reply is a record, and a bare `3` is not
one. Both write ASCII only (any other character is refused, even inside a string,
where JSON itself would allow it), so a byte-level tokeniser's tokens can be checked one
byte at a time. Both are stricter than JSON in their spacing; neither is looser
anywhere, and the tests hold them to Python's own `json` both ways.

Neither state holds the text written, only how far the machine is (in shape mode, how
many characters of text or digits so far, because those are bounded). So the number of
states is finite and small, which is what lets `constrained.py` work out ahead of time
the fewest tokens that can finish a reply from each one.
"""

from typing import NamedTuple

# The most containers (objects and arrays) open at once in `ObjectGrammar`, the top-level
# object included. Each one open is one entry on the stack.
MAX_DEPTH = 4
# Shape mode's bounds, so a value cannot run on for ever.
MAX_TEXT = 40
MAX_DIGITS = 9
MAX_FIELDS = 4

# The kinds of value a shape's key can have.
TEXT = "text"
WHOLE_NUMBER = "whole number"
TRUE_FALSE = "true or false"
KINDS = (TEXT, WHOLE_NUMBER, TRUE_FALSE)

# What `feed` returns when no valid document begins with the text so far.
DEAD = None

_ESCAPES = '"\\/bfnrt'  # the characters that may follow a backslash (and `u`)
_HEX = "0123456789abcdefABCDEF"
_DIGITS = "0123456789"
_LITERALS = {"t": "true", "f": "false", "n": "null"}
_CLOSER = {"{": "}", "[": "]"}


class State(NamedTuple):
    """Where the machine is: `mode` (what it expects next), `stack` (the containers open,
    outermost first) and `sub` (a detail of the mode: inside a string, how far through
    an escape; in a number, which part; in a literal, how much of it is written)."""

    mode: str
    stack: tuple[str, ...] = ()
    sub: object = None


def run(grammar, text: str) -> tuple[State | None, int | None]:
    """Feed `text` to `grammar` from its start: the state reached and None, or, if a
    character is refused, the state before it and that character's index."""
    state = grammar.start()
    for index, character in enumerate(text):
        following = grammar.feed(state, character)
        if following is DEAD:
            return state, index
        state = following
    return state, None


class ObjectGrammar:
    """Any JSON object, at most `MAX_DEPTH` containers deep, in ASCII, with at most one
    space after each `:` and `,`."""

    def start(self) -> State:
        """Nothing written yet: only `{` can begin a reply."""
        return State("start")

    def complete(self, state: State | None) -> bool:
        """Whether the text so far is a whole document: the top-level object has closed."""
        return state is not None and state.mode == "done"

    def feed(self, state: State, character: str) -> State | None:
        """The state after `character`, or `DEAD` if no document begins this way."""
        mode, stack, sub = state
        if mode == "start":
            return State("object_open", ("{",)) if character == "{" else DEAD
        if mode in ("key", "string"):
            return self._in_string(state, character)
        if mode == "number":
            following = self._in_number(sub, character)
            if following == "end":
                # A number has no closing mark: the first character that cannot be
                # part of it ends it, and is then read as whatever comes after a value.
                return self.feed(State("after_value", stack), character)
            return DEAD if following is DEAD else State("number", stack, following)
        if mode == "literal":
            word, written = sub
            if word[written] != character:
                return DEAD
            return State("after_value", stack) if written + 1 == len(word) else State("literal", stack, (word, written + 1))
        if mode == "object_open":  # just after `{`: a key, or `}` at once
            if character == '"':
                return State("key", stack, 0)
            return self._close(stack, "{") if character == "}" else DEAD
        if mode in ("next_key", "next_key_spaced"):  # after `,` in an object: a key
            if character == " " and mode == "next_key":
                return State("next_key_spaced", stack)
            return State("key", stack, 0) if character == '"' else DEAD
        if mode == "colon":
            return State("value", stack) if character == ":" else DEAD
        if mode == "array_open":  # just after `[`: a value, or `]` at once
            if character == "]":
                return self._close(stack, "[")
            return self._value(stack, character)
        if mode in ("value", "next_item"):  # after `:` or after `,` in an array
            if character == " ":
                return State(mode + "_spaced", stack)
            return self._value(stack, character)
        if mode in ("value_spaced", "next_item_spaced"):
            return self._value(stack, character)
        if mode == "after_value":
            top = stack[-1]
            if character == ",":
                return State("next_key" if top == "{" else "next_item", stack)
            return self._close(stack, top) if character == _CLOSER[top] else DEAD
        return DEAD  # "done": nothing may follow the top-level object

    def _value(self, stack: tuple[str, ...], character: str) -> State | None:
        """The first character of a value."""
        if character in "{[":
            if len(stack) == MAX_DEPTH:
                return DEAD
            return State("object_open" if character == "{" else "array_open", stack + (character,))
        if character == '"':
            return State("string", stack, 0)
        if character == "-":
            return State("number", stack, "minus")
        if character == "0":
            return State("number", stack, "zero")
        if character in "123456789":
            return State("number", stack, "whole")
        if character in _LITERALS:
            return State("literal", stack, (_LITERALS[character], 1))
        return DEAD

    def _close(self, stack: tuple[str, ...], opener: str) -> State | None:
        """Close the innermost container, which must have been opened by `opener`."""
        if not stack or stack[-1] != opener:
            return DEAD
        rest = stack[:-1]
        return State("done") if not rest else State("after_value", rest)

    @staticmethod
    def _in_string(state: State, character: str) -> State | None:
        # `sub` is 0 for ordinary characters, 1 just after a backslash, and 2 to 5 inside
        # `\uXXXX` with 0 to 3 of its hex digits read.
        mode, stack, sub = state
        if sub == 0:
            if character == '"':
                return State("colon", stack) if mode == "key" else State("after_value", stack)
            if character == "\\":
                return State(mode, stack, 1)
            # JSON refuses control characters inside a string; this grammar also
            # refuses anything beyond ASCII (see the module's docstring).
            return state if " " <= character <= "\x7f" else DEAD
        if sub == 1:
            if character == "u":
                return State(mode, stack, 2)
            return State(mode, stack, 0) if character in _ESCAPES else DEAD
        if character not in _HEX:
            return DEAD
        return State(mode, stack, 0 if sub == 5 else sub + 1)

    @staticmethod
    def _in_number(part: str, character: str) -> str | None:
        """The next part of a number (`-?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?`),
        "end" if `character` ends it, or `DEAD`."""
        digit = character in _DIGITS
        if part == "minus":
            return ("zero" if character == "0" else "whole") if digit else DEAD
        if part in ("zero", "whole", "fraction"):
            if digit and part != "zero":
                return part
            if character == "." and part != "fraction":
                return "point"
            if character in "eE":
                return "e"
            # After a lone 0, another digit would be a leading zero: refused.
            return DEAD if digit else "end"
        if part == "point":
            return "fraction" if digit else DEAD
        if part == "e":
            return "exponent" if digit else ("e_sign" if character in "+-" else DEAD)
        if part == "e_sign":
            return "exponent" if digit else DEAD
        # "exponent"
        return part if digit else "end"

    def shortest_completion(self, state: State) -> str:
        """The fewest characters that make the text so far a whole document: finish what
        is open (a string, a number, a literal, a missing key or value) with the shortest
        thing that fits, then close every container."""
        mode, stack, sub = state
        if mode == "done":
            return ""
        if mode == "start":
            return "{}"
        finish = {
            "object_open": "}",
            "array_open": "]",
            "next_key": '"":0',
            "next_key_spaced": '"":0',
            "colon": ":0",
            "value": "0",
            "value_spaced": "0",
            "next_item": "0",
            "next_item_spaced": "0",
            "after_value": "",
        }.get(mode)
        if mode in ("key", "string"):
            escape = {0: "", 1: "n"}.get(sub, "0" * (6 - sub))  # finish `\` or `\uXX`
            finish = escape + ('":0' if mode == "key" else '"')
        elif mode == "number":
            finish = "0" if sub in ("minus", "point", "e", "e_sign") else ""
        elif mode == "literal":
            word, written = sub
            finish = word[written:]
        for character in finish:
            state = self.feed(state, character)
        if state.mode == "done":
            return finish
        return finish + "".join(_CLOSER[opener] for opener in reversed(state.stack))

    def describe(self, state: State | None) -> str:
        """The state in words, for a message: what the machine expects and what is open."""
        if state is None:
            return "refused"
        words = {
            "start": "nothing written yet; expects {",
            "done": "complete: the top-level object has closed",
            "object_open": "just after {; expects a key or }",
            "next_key": "after a comma in an object; expects a key",
            "next_key_spaced": "after a comma and a space in an object; expects a key",
            "key": "inside a key's string",
            "colon": "after a key; expects :",
            "value": "after a colon; expects a value",
            "value_spaced": "after a colon and a space; expects a value",
            "array_open": "just after [; expects a value or ]",
            "next_item": "after a comma in an array; expects a value",
            "next_item_spaced": "after a comma and a space in an array; expects a value",
            "string": "inside a string value",
            "number": "inside a number",
            "literal": "inside true, false or null",
            "after_value": "after a value; expects , or a closing bracket",
        }[state.mode]
        if state.mode == "number":
            words += f" ({state.sub})"
        elif state.mode == "literal":
            words = f"inside {state.sub[0]}"
        if state.mode in ("key", "string") and state.sub:
            words += ", inside an escape"
        open_ = "".join(state.stack)
        return f"{words} (open: {open_})" if open_ else words


class ShapeGrammar:
    """One record of a fixed shape: `{"key":value,...}` with the keys in the order given,
    each value of its key's kind, and no spaces."""

    def __init__(self, fields: list[tuple[str, str]]):
        """`fields` is a list of `(key, kind)`, `kind` one of `TEXT`, `WHOLE_NUMBER` and
        `TRUE_FALSE`; at most `MAX_FIELDS` keys, each printable ASCII without `"` or `\\`."""
        if len(fields) > MAX_FIELDS:
            raise ValueError(f"A shape has at most {MAX_FIELDS} keys.")
        keys = [key for key, _ in fields]
        if len(set(keys)) != len(keys):
            raise ValueError("A key appears twice in the shape.")
        for key, kind in fields:
            if kind not in KINDS:
                raise ValueError(f"{kind!r} is not a kind of value; choose {', '.join(KINDS)}.")
            if not key or len(key) > MAX_TEXT or not all(_plain(character) for character in key):
                raise ValueError(
                    f"The key {key!r} must be 1 to {MAX_TEXT} printable ASCII characters without \" or \\."
                )
        self.fields = list(fields)
        # The record as a list of pieces: fixed text, then a value, then fixed text...
        # For name (text) and count (whole number): '{"name":', TEXT, ',"count":', WHOLE_NUMBER, '}'.
        pieces: list[str | tuple[str]] = []
        fixed = "{"
        for index, (key, kind) in enumerate(fields):
            fixed += ("," if index else "") + f'"{key}":'
            pieces += [fixed, (kind,)]
            fixed = ""
        pieces.append(fixed + "}")
        self.pieces = pieces

    def start(self) -> State:
        """Nothing written yet: the first piece, `{`, from its first character."""
        return self._enter(0)

    def _enter(self, index: int) -> State:
        # `sub` for fixed text: how many of its characters are written; for a value,
        # see `feed`. The state's stack holds the piece's index.
        if index == len(self.pieces):
            return State("done")
        piece = self.pieces[index]
        if isinstance(piece, str):
            return State("fixed", (index,), 0)
        return State(piece[0], (index,), None)

    def complete(self, state: State | None) -> bool:
        """Whether the record is whole: its closing `}` is written."""
        return state is not None and state.mode == "done"

    # [excerpt: json_machine]
    def feed(self, state: State, character: str) -> State | None:
        """The state after `character`, or `DEAD` if no record of this shape begins this way."""
        mode, place, sub = state
        if mode == "done":
            return DEAD
        index = place[0]
        if mode == "fixed":
            piece = self.pieces[index]
            if piece[sub] != character:
                return DEAD
            return self._enter(index + 1) if sub + 1 == len(piece) else State("fixed", place, sub + 1)
        if mode == TEXT:  # `sub`: None before the opening quote, then characters written
            if sub is None:
                return State(TEXT, place, 0) if character == '"' else DEAD
            if character == '"':
                return self._enter(index + 1)
            return State(TEXT, place, sub + 1) if sub < MAX_TEXT and _plain(character) else DEAD
        if mode == WHOLE_NUMBER:  # `sub`: None, "minus", "zero", or the digits written
            if character in _DIGITS:
                if sub is None or sub == "minus":
                    return State(WHOLE_NUMBER, place, "zero" if character == "0" else 1)
                if sub == "zero" or sub == MAX_DIGITS:
                    return DEAD  # a leading zero, or one digit too many
                return State(WHOLE_NUMBER, place, sub + 1)
            if character == "-" and sub is None:
                return State(WHOLE_NUMBER, place, "minus")
            if sub is None or sub == "minus":
                return DEAD
            # The number has ended; the character belongs to the next fixed piece.
            return self.feed(self._enter(index + 1), character)
        # TRUE_FALSE: `sub` is what has been written of `true` or `false`.
        written = (sub or "") + character
        word = "true" if "true".startswith(written) else "false" if "false".startswith(written) else None
        if word is None:
            return DEAD
        return self._enter(index + 1) if written == word else State(TRUE_FALSE, place, written)
    # [/excerpt: json_machine]

    def shortest_completion(self, state: State) -> str:
        """The fewest characters that finish the record: the rest of the current piece,
        then each later piece, with the shortest value of each kind (`""`, `0`, `true`)."""
        if state.mode == "done":
            return ""
        index = state.stack[0]
        mode, sub = state.mode, state.sub
        if mode == "fixed":
            finish = self.pieces[index][sub:]
        elif mode == TEXT:
            finish = '""' if sub is None else '"'
        elif mode == WHOLE_NUMBER:
            finish = "0" if sub in (None, "minus") else ""
        else:
            word = "false" if sub and sub.startswith("f") else "true"
            finish = word[len(sub or ""):]
        shortest = {TEXT: '""', WHOLE_NUMBER: "0", TRUE_FALSE: "true"}
        rest = "".join(piece if isinstance(piece, str) else shortest[piece[0]] for piece in self.pieces[index + 1:])
        return finish + rest

    def describe(self, state: State | None) -> str:
        """The state in words, for a message: which piece of the record the machine is in."""
        if state is None:
            return "refused"
        if state.mode == "done":
            return "complete: the record's } is written"
        index = state.stack[0]
        piece = self.pieces[index]
        if state.mode == "fixed":
            return f"writing the fixed text {piece!r}, {state.sub} of {len(piece)} characters written"
        key = self.fields[(index - 1) // 2][0]
        sub = state.sub
        if state.mode == TEXT:
            done = "its opening quote comes next" if sub is None else f"{sub} character{'' if sub == 1 else 's'} written"
        elif state.mode == WHOLE_NUMBER:
            done = {None: "nothing written yet", "minus": "a minus written",
                    "zero": "0 written, so no digit may follow"}.get(sub) or f"{sub} digit{'' if sub == 1 else 's'} written"
        else:
            done = "nothing written yet" if sub is None else f"{sub!r} written"
        return f"writing the value of {key!r} ({state.mode}): {done}"


def _plain(character: str) -> bool:
    # Printable ASCII other than the quote and the backslash: text that needs no escape.
    return " " <= character <= "~" and character not in '"\\'
