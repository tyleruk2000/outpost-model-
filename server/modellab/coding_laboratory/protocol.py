"""Treat every debugger event as untrusted container output, including printed JSON."""
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, TypeAdapter


def check_preview(text: str) -> str:
    if len(text.encode("utf-8")) > 512:
        raise ValueError("Text preview exceeds 512 UTF-8 bytes.")
    return text


Preview = Annotated[str, Field(max_length=512), AfterValidator(check_preview)]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class TextValue(Message):
    text: Preview


class TensorValue(Message):
    shape: list[Annotated[int, Field(ge=0)]] = Field(max_length=128)
    dtype: str = Field(max_length=64)
    values: list[StrictBool | StrictInt | float | Annotated[StrictStr, Field(max_length=100)]] = Field(max_length=16)


class Paused(Message):
    kind: Literal["paused"]
    line: int = Field(ge=1, le=32768)
    function: str = Field(max_length=256)
    locals: dict[Annotated[str, Field(max_length=80)], TextValue | TensorValue] = Field(max_length=32)


class Output(Message):
    kind: Literal["output"]
    text: Preview


class Failed(Message):
    kind: Literal["error"]
    text: str = Field(max_length=2048)


class Finished(Message):
    kind: Literal["finished"]


EVENT = TypeAdapter(Annotated[Paused | Output | Failed | Finished, Field(discriminator="kind")])
