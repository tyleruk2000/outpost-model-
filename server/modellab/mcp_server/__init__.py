"""The lab as an MCP server: four read-only tools over its runs and datasets.

`tools.py` describes the tools, `records.py` decides what of a run or a dataset a tool
may return, and `protocol.py` answers one MCP request (bytes and headers in, bytes out)
without touching the network, so the same handler can serve an HTTP route and the
Agents lab in process.
"""
