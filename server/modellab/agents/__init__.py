"""Agents lab: a local model in a loop with a small set of safe tools, with nothing hidden.

Every model request and reply is saved byte for byte, every tool request gets the
host's verdict, and every run is checked by code against a fixed task with a known
answer. The model is whatever Ollama model the person chooses; the lab sends nothing
until they press a button.
"""
