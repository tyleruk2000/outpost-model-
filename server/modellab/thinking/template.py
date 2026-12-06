"""Read a chat template for the parts that switch thinking, and render the checked one.

Ollama builds the model's input text from the chat template (a Go template) and does not
return that text. `mark_lines` finds the template lines that decide thinking, for any
model. `render_prompt` writes out the input only for the template it was checked against:
the installed `qwen3:0.6b` template, whose rendered text gave the same `prompt_eval_count`
as the chat request when sent to Ollama in raw mode (see docs/concepts/thinking-models.md).
"""

import re

# [excerpt: thinking_template]
# What each mark means, and the pattern that finds it. A line may carry several.
MARKS = {
    "is_think_set": (r"\$\.IsThinkSet\b", "True only when the request set the think field, either way."),
    "think_value": (r"\$\.Think\b", "The value of the request's think field."),
    "think_switch": (r"(?<![<\w])/think\b", "Text added to the last user message when thinking is on."),
    "no_think": (r"/no_think\b", "Text added to the last user message when thinking is off."),
    "think_tag": (r"<think>", "The tag that opens the thinking section."),
    "think_end": (r"</think>", "The tag that closes the thinking section."),
    "earlier_thinking": (r"\.Thinking\b", "Thinking text from an earlier reply, written back between the tags."),
}

# sha256 of the `qwen3:0.6b` template read from Ollama 0.40.16 on 6 December 2026.
QWEN3_TEMPLATE_SHA256 = "ae370d884f108d16e7cc8fd5259ebc5773a0afa6e078b11f4ed7e39a27e0dfc4"


def mark_lines(template: str) -> list[dict]:
    """Number every template line and list which thinking marks it contains."""
    lines = []
    for number, text in enumerate(template.split("\n"), 1):
        marks = [name for name, (pattern, _) in MARKS.items() if re.search(pattern, text)]
        lines.append({"number": number, "text": text, "marks": marks})
    return lines


def render_prompt(template_sha256: str | None, messages: list[dict], think: bool | None) -> str | None:
    """Write out the text the checked Qwen3 template makes for one user message.

    Follows the template's branches for this case only: no system message, no tools and
    one user turn. With think set, the last user message ends with " /think" or
    " /no_think"; with it off, the reply also starts with an empty thinking section,
    so the model's first words are already past it. Returns None for anything else."""
    if template_sha256 != QWEN3_TEMPLATE_SHA256 or len(messages) != 1 or messages[0]["role"] != "user":
        return None
    switch = "" if think is None else " /think" if think else " /no_think"
    reply_start = "<think>\n\n</think>\n\n" if think is False else ""
    return (f"<|im_start|>user\n{messages[0]['content']}{switch}<|im_end|>\n"
            f"<|im_start|>assistant\n{reply_start}")
# [/excerpt]
