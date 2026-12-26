"""Code mode: a model writes one short program against the tools, and the lab's interpreter runs it.

`interface` turns an MCP tool list into the typed interface the model is given;
`interpreter` walks the parse tree of a small subset of Python itself; `child` runs
the interpreter in a child process; `host` is the parent's side of that child.
"""
