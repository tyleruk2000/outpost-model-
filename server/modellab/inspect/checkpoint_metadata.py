"""A non-executing preflight for the small protocol-2 vocabulary the GPT writer uses.

Checking only a GLOBAL name is insufficient: the arguments to a storage or tensor
constructor determine its allocation. This reader never resolves or calls a
serialised function. Only after validating every construction may torch.load read
the original bytes with weights_only=True on the CPU.
"""
import math
import pickletools
import re
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum

MAX_OBJECTS = 100_000
MAX_METADATA_BYTES = 2 * 1024**2


class InvalidMetadata(ValueError):
    pass


class MetadataLimit(ValueError):
    pass


class _Constructor(Enum):
    ORDERED = "collections OrderedDict"
    TENSOR = "torch._utils _rebuild_tensor_v2"
    FLOAT = "torch FloatStorage"
    BYTE = "torch ByteStorage"
    BYTES = "_codecs encode"


@dataclass(frozen=True)
class Storage:
    key: str
    elements: int
    item_bytes: int
    device: str = "cpu"


@dataclass(frozen=True)
class Tensor:
    storage: Storage
    shape: tuple[int, ...]


def _require(ok):
    if not ok:
        raise InvalidMetadata


def _storage(record, sizes):
    _require(type(record) is tuple and len(record) == 5)
    tag, dtype, key, device, elements = record
    _require(tag == "storage" and dtype in (_Constructor.FLOAT, _Constructor.BYTE))
    _require(type(key) is str and key in sizes and type(elements) is int and elements > 0)
    _require(type(device) is str and re.fullmatch(r"cpu|(?:mps|cuda)(?::[0-9]{1,2})?", device))
    width = 4 if dtype is _Constructor.FLOAT else 1
    _require(elements * width == sizes[key])
    return Storage(key, elements, width, device)


def _tensor(args):
    _require(type(args) is tuple and len(args) == 6)
    storage, offset, shape, stride, grad, hooks = args
    _require(type(storage) is Storage and type(offset) is int and offset == 0 and grad is False)
    _require(type(hooks) is OrderedDict and not hooks)
    _require(type(shape) is tuple and type(stride) is tuple and len(shape) == len(stride) <= 2)
    _require(all(type(n) is int and n > 0 for n in (*shape, *stride)))
    _require(math.prod(shape) == storage.elements)
    _require(all(stride[i] == math.prod(shape[i + 1:]) for i in range(len(shape))))
    return Tensor(storage, shape)


def _insert(target, items):
    _require(type(target) in (dict, OrderedDict) and len(items) % 2 == 0)
    for index in range(0, len(items), 2):
        key = items[index]
        _require(type(key) in (str, int) and key not in target)
        target[key] = items[index + 1]


def _check_tree(node, depth, budget):
    # Cap expanded work too, including repeated references and cyclic/damaged metadata.
    budget[0] -= 1
    if depth > 32 or budget[0] < 0:
        raise MetadataLimit
    if type(node) in (dict, OrderedDict, list, tuple):
        for value in node.values() if isinstance(node, dict) else node:
            _check_tree(value, depth + 1, budget)
    else:
        _require(type(node) in (str, int, float, bytes, bool, type(None), Tensor))


def parse(raw: bytes, sizes: dict[str, int]) -> dict:
    """Read data and symbolic tensors. A later native decode can allocate only verified storages."""
    stack, frames, memo = [], [], {}
    byte_count = 0
    tree_budget = [MAX_OBJECTS]
    for index, (op, value, offset) in enumerate(pickletools.genops(raw)):
        if index > MAX_OBJECTS or len(frames) > 32:
            raise MetadataLimit
        name = op.name
        if name == "PROTO":
            _require(index == 0 and value == 2)
        elif index == 0:
            raise InvalidMetadata
        elif name == "MARK":
            frames.append(stack)
            stack = []
        elif name in ("TUPLE", "APPENDS", "SETITEMS"):
            items, stack = stack, frames.pop()
            if name == "TUPLE":
                stack.append(tuple(items))
            elif name == "APPENDS":
                _require(type(stack[-1]) is list)
                stack[-1].extend(items)
            else:
                _insert(stack[-1], items)
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            count = int(name[-1])
            _require(len(stack) >= count)
            stack[-count:] = [tuple(stack[-count:])]
        elif name in ("BINPUT", "LONG_BINPUT"):
            _require(0 <= value <= MAX_OBJECTS and value not in memo)
            memo[value] = stack[-1]
        elif name in ("BINGET", "LONG_BINGET"):
            stack.append(memo[value])
        elif name in ("BININT", "BININT1", "BININT2", "LONG1"):
            _require(value.bit_length() <= 64)
            stack.append(value)
        elif name in ("BINFLOAT", "BINUNICODE"):
            stack.append(value)
        elif name in ("NEWTRUE", "NEWFALSE", "NONE", "EMPTY_TUPLE", "EMPTY_LIST", "EMPTY_DICT"):
            stack.append({"NEWTRUE": True, "NEWFALSE": False, "NONE": None,
                          "EMPTY_TUPLE": (), "EMPTY_LIST": [], "EMPTY_DICT": {}}[name])
        elif name == "APPEND":
            item = stack.pop()
            _require(type(stack[-1]) is list)
            stack[-1].append(item)
        elif name == "SETITEM":
            item, key = stack.pop(), stack.pop()
            _insert(stack[-1], (key, item))
        elif name == "GLOBAL":
            stack.append(_Constructor(value))
        elif name == "BINPERSID":
            stack[-1] = _storage(stack[-1], sizes)
        elif name == "REDUCE":
            args, constructor = stack.pop(), stack.pop()
            if constructor is _Constructor.ORDERED:
                _require(type(args) is tuple and not args)
                result = OrderedDict()
            elif constructor is _Constructor.BYTES:
                _require(type(args) is tuple and len(args) == 2 and type(args[0]) is str and args[1] == "latin1")
                byte_count += len(args[0])
                if byte_count > MAX_METADATA_BYTES:
                    raise MetadataLimit
                result = args[0].encode("latin1")
            elif constructor is _Constructor.TENSOR:
                result = _tensor(args)
            else:
                raise InvalidMetadata
            stack.append(result)
        elif name == "BUILD":
            # state_dict's OrderedDict attaches module version notes here.
            state = stack.pop()
            _require(type(stack[-1]) is OrderedDict and type(state) is dict and state.keys() == {"_metadata"})
            _check_tree(state, 0, tree_budget)
        elif name == "STOP":
            _require(offset == len(raw) - 1 and not frames and len(stack) == 1 and type(stack[0]) is dict)
            _check_tree(stack[0], 0, tree_budget)
            return stack[0]
        else:
            raise InvalidMetadata
    raise InvalidMetadata
