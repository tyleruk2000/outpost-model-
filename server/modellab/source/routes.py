"""HTTP routes for the code excerpts: list them, and read one."""

from fastapi import APIRouter

from modellab.source import excerpts

router = APIRouter()


@router.get("/api/source")
def list_excerpts() -> list[dict]:
    """Every excerpt's name, file and title, in the order they appear in the code."""
    return [
        {"name": excerpt.name, "file": excerpt.file, "title": excerpt.title}
        for excerpt in excerpts.all_excerpts().values()
    ]


@router.get("/api/source/{name}")
def read_excerpt(name: str) -> dict:
    """An excerpt and its original file lines, including gaps between regions."""
    excerpt = excerpts.get(name)
    return {
        "name": excerpt.name,
        "file": excerpt.file,
        "start_line": excerpt.start_line,
        "code": excerpt.code,
        **({"line_numbers": excerpt.line_numbers} if excerpt.line_numbers else {}),
    }
