"""Explicitly download the optional Delta Lake lesson's pinned JARs."""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from staging import LessonError, StagedOutput

MAVEN = "https://repo.maven.apache.org/maven2"
LOCK = Path(__file__).with_name("jars.lock.json")


@dataclass(frozen=True)
class JarPin:
    group: str
    artifact: str
    version: str
    bytes: int
    sha256: str

    @property
    def filename(self):
        return f"{self.artifact}-{self.version}.jar"

    @property
    def url(self):
        group = self.group.replace(".", "/")
        return f"{MAVEN}/{group}/{self.artifact}/{self.version}/{self.filename}"


def jar_pins():
    try:
        pins = [JarPin(**entry) for entry in json.loads(LOCK.read_text(encoding="utf-8"))]
        if not pins or len(pins) != len({pin.filename for pin in pins}):
            raise ValueError
        for pin in pins:
            if not (re.fullmatch(r"[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)+", pin.group)
                    and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", pin.artifact)
                    and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", pin.version)
                    and type(pin.bytes) is int and 0 < pin.bytes <= 64 * 1024 * 1024
                    and re.fullmatch(r"[0-9a-f]{64}", pin.sha256)):
                raise ValueError
    except (OSError, TypeError, ValueError):
        raise LessonError("The local Delta Lake JAR lock could not be read.") from None
    return pins


def copy_pinned(source, target, pin):
    """Verify the exact bytes written, with the pinned size as a hard limit."""
    digest = hashlib.sha256()
    remaining = pin.bytes
    while remaining:
        chunk = source.read(min(remaining, 128 * 1024))
        if not chunk:
            break
        target.write(chunk)
        digest.update(chunk)
        remaining -= len(chunk)
    if remaining or source.read(1) or digest.hexdigest() != pin.sha256:
        raise LessonError(f"{pin.filename} failed its size or SHA-256 pin.")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, new_url):
        return None


def download(output):
    pins = jar_pins()
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with StagedOutput(output) as staging:
        for pin in pins:
            print(f"Downloading {pin.filename}", flush=True)
            with opener.open(pin.url, timeout=30) as source:
                with (staging.path / pin.filename).open("xb") as target:
                    copy_pinned(source, target, pin)
        staging.publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    try:
        download(args.output)
    except (LessonError, OSError) as error:
        parser.exit(1, f"JAR setup stopped. {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "JAR setup cancelled.\n")
    print(f"Verified Delta Lake JARs are in {args.output.absolute()}.")


if __name__ == "__main__":
    main()
