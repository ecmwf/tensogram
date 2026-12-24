#!/usr/bin/env python3
# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.
"""Check the exceptions of the container image scan (`.trivyignore.yaml`).

Every exception needs an id, a reason, an end date at most 90 days ahead and
"Approved by @name" of a maintainer. The maintainers are the owners on the `*`
line of `.github/CODEOWNERS`.

Trivy ignores keys that it does not know and applies an entry without an end
date for ever, so the file is checked strictly.
"""

from __future__ import annotations

import datetime
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
EXCEPTIONS = ROOT / ".trivyignore.yaml"
CODEOWNERS = ROOT / ".github" / "CODEOWNERS"

MAX_DAYS = 90
MIN_REASON_WORDS = 4
ENTRY_KEYS = ("id", "paths", "purls", "expired_at", "statement")
APPROVAL = re.compile(r"Approved by @([A-Za-z0-9-]+(?:/[A-Za-z0-9_.-]+)?)(?![\w-])")


class ExceptionsError(Exception):
    """The list of exceptions, or the list of maintainers, cannot be used."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """A YAML loader that refuses a key written twice, as Trivy does."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            if key.value in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key.value!r}", key.start_mark
                )
            seen.add(key.value)
        return super().construct_mapping(node, deep)


def maintainers(codeowners: Path) -> set[str]:
    """The owners on the last `*` line, in lower case and without the `@`."""
    try:
        lines = codeowners.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise ExceptionsError(f"cannot read {codeowners}: {error}") from error
    owners: set[str] = set()
    for line in lines:
        words = line.split("#", 1)[0].split()
        if words and words[0] == "*":
            owners = {word[1:].lower() for word in words[1:] if word.startswith("@")}
    if not owners:
        raise ExceptionsError(f"no maintainers on the `*` line of {codeowners}")
    return owners


def load(path: Path) -> list:
    """The entries of the exceptions file."""
    try:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        # ValueError: a date that does not exist. TypeError: a key that is a list.
        raise ExceptionsError(f"cannot read {path.name}: {error}") from error
    if not isinstance(document, dict) or "vulnerabilities" not in document:
        raise ExceptionsError(f"{path.name} must hold a `vulnerabilities:` list")
    others = [str(key) for key in document if key != "vulnerabilities"]
    if others:
        raise ExceptionsError(
            f"{path.name}: unknown key {', '.join(others)}: "
            "only exceptions for vulnerabilities are allowed"
        )
    entries = document["vulnerabilities"]
    if not isinstance(entries, list):
        raise ExceptionsError(f"{path.name}: `vulnerabilities` must be a list ([] for none)")
    return entries


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _date_problem(value: object, today: datetime.date) -> str | None:
    if value is None:
        return "no expired_at (the end date)"
    # `datetime` is a subclass of `date`; a time of day is not accepted.
    if not isinstance(value, datetime.date) or isinstance(value, datetime.datetime):
        return "expired_at must be a date written as YYYY-MM-DD, without quotes"
    if value <= today:
        return f"the exception has ended: expired_at is {value}"
    if (value - today).days > MAX_DAYS:
        return f"expired_at {value} is more than {MAX_DAYS} days ahead"
    return None


def _statement_problems(value: object, owners: set[str]) -> list[str]:
    if not _is_text(value):
        return ["no statement (the reason and the approval)"]
    problems = []
    names = [name.rstrip(".") for name in APPROVAL.findall(value)]
    if not names:
        problems.append("the statement has no 'Approved by @name'")
    problems += [
        f"@{name} is not a maintainer (see the `*` line of .github/CODEOWNERS)"
        for name in names
        if name.lower() not in owners
    ]
    reason = APPROVAL.sub(" ", value)
    if len(re.findall(r"[^\W\d_]+", reason)) < MIN_REASON_WORDS:
        problems.append("no reason: say in a sentence why the exception is safe for now")
    return problems


def entry_problems(entry: object, owners: set[str], today: datetime.date) -> list[str]:
    """Everything that is wrong with one entry."""
    if not isinstance(entry, dict):
        return ["the entry is not a mapping of keys to values"]
    problems = [f"unknown key {key!r}" for key in entry if key not in ENTRY_KEYS]
    if not _is_text(entry.get("id")):
        problems.append("no id")
    for key in ("paths", "purls"):
        if key in entry:
            value = entry[key]
            # Trivy reads an empty list as "everywhere".
            if not (isinstance(value, list) and value and all(map(_is_text, value))):
                problems.append(f"{key} must be a list with at least one text")
    date_problem = _date_problem(entry.get("expired_at"), today)
    if date_problem:
        problems.append(date_problem)
    return problems + _statement_problems(entry.get("statement"), owners)


def check() -> tuple[list[dict], bool]:
    """Print one line per entry. Returns the entries and whether all are valid."""
    try:
        owners = maintainers(CODEOWNERS)
        entries = load(EXCEPTIONS)
    except ExceptionsError as error:
        print(f"FAIL: {error}")
        return [], False
    today = datetime.datetime.now(datetime.timezone.utc).date()
    valid = True
    for number, entry in enumerate(entries, start=1):
        name = entry.get("id") if isinstance(entry, dict) else None
        label = f"entry {number} ({name})" if name else f"entry {number}"
        problems = entry_problems(entry, owners, today)
        if problems:
            valid = False
            print(f"FAIL: {label}: {'; '.join(problems)}")
        else:
            approved = ", ".join(f"@{n.rstrip('.')}" for n in APPROVAL.findall(entry["statement"]))
            print(f"ok: {label} until {entry['expired_at']}, approved by {approved}")
    if not entries:
        print(f"ok: {EXCEPTIONS.name} has no exceptions")
    return entries, valid


def main() -> int:
    _, valid = check()
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
