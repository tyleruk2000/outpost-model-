"""The one error the control lab's fleet code raises, with a code a page can act on.

Its message and hint are always the lab's own words. Anything a machine said, and any
value a page needs to show the state (the reason a machine could not be reached, the
clock difference in seconds, both protocol versions), is in `detail`, which holds only
values already checked: fixed words, whole numbers, identities that fully matched their
pattern, and text passed through `clean_text`. No error ever holds a key.
"""

from modellab.errors import LabError


class FleetError(LabError):
    """A fleet exchange that did not give a usable answer, or an address refused."""

    def __init__(self, code: str, message: str, hint: str | None = None, *, status: int = 502,
                 detail: dict | None = None):
        super().__init__(code, message, hint, status=status)
        self.detail = dict(detail or {})

    def as_body(self) -> dict:
        """The lab's error shape, with `detail`'s fields beside `code`."""
        return {"error": {**self.detail, "code": self.code, "message": self.message, "hint": self.hint}}

    def __repr__(self) -> str:
        return f"FleetError(code={self.code!r}, status={self.status}, detail={self.detail!r})"
