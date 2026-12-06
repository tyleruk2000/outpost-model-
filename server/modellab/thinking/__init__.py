"""Thinking models: one question asked with the model's thinking section on and off.

The lab asks an installed local Ollama model, saves the exact request, every streamed
piece of text with the time it arrived, and Ollama's own counts, then checks the answer
against an authored expected answer. Nothing here can see inside the model: the thinking
text is output the model wrote, not a record of its internal calculation.
"""
