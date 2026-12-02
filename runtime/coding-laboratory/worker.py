"""Container entry point. Read edited source and debugger commands on stdin."""
import contextlib
import dis
import json
import math
import pdb
import sys
import traceback
import types
from pathlib import Path

OUTPUT = sys.stdout


def emit(kind, **fields):
    print(json.dumps({"kind": kind, **fields}, allow_nan=False), file=OUTPUT, flush=True)


def text_preview(text):
    """Fit a preview in 512 UTF-8 bytes and finish at a character boundary."""
    prefix = text[:512].encode("utf-8", errors="replace")
    if len(text) <= 512 and len(prefix) <= 512:
        return prefix.decode()
    suffix = "… [shortened]"
    return prefix[:512 - len(suffix.encode())].decode(errors="ignore") + suffix


class Console:
    def write(self, value):
        if value:
            emit("output", text=text_preview(value))
        return len(value)

    def flush(self):
        pass


def value_preview(value):
    torch = sys.modules.get("torch")
    if torch and isinstance(value, torch.Tensor) and value.layout == torch.strided:
        tensor = value.detach()
        # Index only the requested cells, including when the tensor is a huge view.
        cells = []
        for flat_index in range(min(16, tensor.numel())):
            coords = []
            for size in reversed(tensor.shape):
                flat_index, coord = divmod(flat_index, size)
                coords.append(coord)
            cell = tensor[tuple(reversed(coords))].item()
            if type(cell) is int and abs(cell) >= 2**53:
                # A JavaScript number would round this integer in the browser.
                cell = str(cell)
            elif type(cell) is complex or type(cell) is float and not math.isfinite(cell):
                cell = str(cell)
            cells.append(cell)
        return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "values": cells}
    if type(value) in (int, float, bool, str, type(None)):
        return {"text": text_preview(str(value))}
    return None


def executable_lines(code):
    lines = {line for _, line in dis.findlinestarts(code)}
    for item in code.co_consts:
        if isinstance(item, types.CodeType):
            lines.update(executable_lines(item))
    return lines


class LessonDebugger(pdb.Pdb):
    def __init__(self, filename):
        super().__init__(readrc=False)
        self.filename = filename

    def dispatch_call(self, frame, arg):
        if frame.f_code.co_filename == self.filename:
            return super().dispatch_call(frame, arg)
        return None

    # The UI marks a statement about to execute. pdb also reports call, return
    # and exception events, whose line numbers do not have that meaning.
    def user_call(self, frame, argument_list):
        pass

    def user_return(self, frame, return_value):
        pass

    def user_exception(self, frame, exc_info):
        pass

    def interaction(self, frame, traceback_object):
        if frame.f_code.co_filename != self.filename:
            self.set_step()
            return
        values = {}
        for name, value in frame.f_locals.items():
            if not name.startswith("_") and len(values) < 32:
                preview = value_preview(value)
                if preview is not None:
                    values[name[:80]] = preview
        emit("paused", line=frame.f_lineno, function=frame.f_code.co_name, locals=values)
        message = sys.stdin.readline()
        action = json.loads(message)["action"] if message else "quit"
        if action == "next":
            self.set_next(frame)
        elif action == "step":
            self.set_step()
        elif action == "continue":
            self.set_continue()
        else:
            self.set_quit()


def main():
    config = json.loads(sys.stdin.readline())
    path = Path("experiment.py").resolve()
    path.write_text(config["source"], encoding="utf-8")
    script = compile(config["source"], str(path), "exec")
    namespace = {"__name__": "__main__", "__file__": str(path)}
    with contextlib.redirect_stdout(Console()), contextlib.redirect_stderr(Console()):
        if config["debug"]:
            debugger = LessonDebugger(str(path))
            lines = executable_lines(script)
            for line in config["breakpoints"]:
                if line not in lines:
                    raise ValueError(f"Line {line} has no executable Python statement.")
                error = debugger.set_break(str(path), line)
                if error:
                    raise ValueError(error)
            debugger.run(script, namespace)
        else:
            exec(script, namespace)
    emit("finished")


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        detail = "".join(traceback.format_exception(error, limit=3))
        emit("error", text=detail[-2048:])
