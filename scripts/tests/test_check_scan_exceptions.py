"""The exceptions list of the image scan is checked strictly."""

from __future__ import annotations

import datetime

import pytest

REASON = "The affected code is never reached by this image."


def in_days(days: int) -> str:
    today = datetime.datetime.now(datetime.timezone.utc).date()
    return (today + datetime.timedelta(days=days)).isoformat()


def entry(**changes: str | None) -> str:
    fields = {
        "id": "CVE-2026-0001",
        "expired_at": in_days(30),
        "statement": f"{REASON} Approved by @alice",
    }
    fields.update(changes)
    lines = [f"{key}: {value}" for key, value in fields.items() if value is not None]
    return "  - " + "\n    ".join(lines) + "\n"


def check(tree, text: str):
    tree.exceptions(text)
    return tree.run("check_scan_exceptions.py")


def listing(*entries: str) -> str:
    return "vulnerabilities:\n" + "".join(entries)


def test_empty_list_passes(tree):
    result = check(tree, "# only a comment\nvulnerabilities: []\n")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "no exceptions" in result.stdout


def test_valid_entry_passes_and_is_printed(tree):
    result = check(tree, listing(entry(purls="[pkg:apk/alpine/musl]", paths="[usr/bin/x]")))
    assert result.returncode == 0, result.stdout
    lines = [line for line in result.stdout.splitlines() if "CVE-2026-0001" in line]
    assert len(lines) == 1
    assert in_days(30) in lines[0]
    assert "@alice" in lines[0]


def test_one_line_per_entry(tree):
    result = check(tree, listing(entry(), entry(id="GHSA-aaaa", expired_at=None)))
    assert result.returncode == 1
    assert sum("CVE-2026-0001" in line for line in result.stdout.splitlines()) == 1
    assert sum("GHSA-aaaa" in line for line in result.stdout.splitlines()) == 1


@pytest.mark.parametrize("days", [1, 90])
def test_end_date_within_90_days_passes(tree, days):
    result = check(tree, listing(entry(expired_at=in_days(days))))
    assert result.returncode == 0, result.stdout


def test_maintainer_names_are_not_case_sensitive(tree):
    result = check(tree, listing(entry(statement=f"{REASON} Approved by @Bob.")))
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"id": None}, "no id"),
        ({"id": "''"}, "no id"),
        ({"statement": None}, "no statement"),
        ({"statement": "Approved by @alice"}, "no reason"),
        ({"statement": "'Ok. Approved by @alice'"}, "no reason"),
        ({"expired_at": None}, "no expired_at"),
        ({"expired_at": in_days(0)}, "has ended"),
        ({"expired_at": in_days(-1)}, "has ended"),
        ({"expired_at": in_days(91)}, "more than 90 days"),
        ({"expired_at": f"'{in_days(5)}'"}, "YYYY-MM-DD"),
        ({"expired_at": f"{in_days(5)} 10:00:00"}, "YYYY-MM-DD"),
        ({"expired_at": "soon"}, "YYYY-MM-DD"),
        ({"statement": REASON}, "Approved by @name"),
        ({"statement": f"{REASON} Approved by @carol"}, "@carol is not a maintainer"),
        (
            {"statement": f"{REASON} Approved by @alice. Approved by @mallory"},
            "@mallory is not a maintainer",
        ),
        ({"statement": f"{REASON} Approved by @alice_2"}, "Approved by @name"),
        ({"severity": "HIGH"}, "unknown key"),
        ({"paths": "usr/bin/x"}, "paths"),
        ({"paths": "[]"}, "paths"),
        ({"purls": "[1]"}, "purls"),
    ],
)
def test_bad_entry_fails(tree, changes, message):
    result = check(tree, listing(entry(**changes)))
    assert result.returncode == 1, result.stdout
    assert message in result.stdout


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "vulnerabilities"),
        ("# nothing\n", "vulnerabilities"),
        ("- a\n", "vulnerabilities"),
        ("vulnerabilities:\n", "must be a list"),
        ("vulnerabilities: {}\n", "must be a list"),
        ("vulnerabilities: [CVE-2026-0001]\n", "not a mapping"),
        ("vulnerabilities: []\nsecrets: []\n", "secrets"),
        ("vulnerabilities: []\nmisconfigurations:\n  - id: X\n", "misconfigurations"),
        ("vulnerabilities: []\nlicenses:\n  - id: X\n", "licenses"),
        ("vulnerabilities: []\nother: 1\n", "unknown key"),
        ("vulnerabilities: []\nvulnerabilities: []\n", "duplicate key"),
        ("vulnerabilities:\n  - id: a\n    id: b\n", "duplicate key"),
        ("vulnerabilities: [\n", "cannot read"),
        ("vulnerabilities: []\n---\nvulnerabilities: []\n", "cannot read"),
        ("vulnerabilities:\n  - expired_at: 2027-02-30\n", "cannot read"),
    ],
)
def test_bad_file_fails(tree, text, message):
    result = check(tree, text)
    assert result.returncode == 1, result.stdout
    assert message in result.stdout
    assert "Traceback" not in result.stderr


def test_missing_file_fails(tree):
    (tree.root / ".trivyignore.yaml").unlink()
    result = tree.run("check_scan_exceptions.py")
    assert result.returncode == 1
    assert "cannot read" in result.stdout


@pytest.mark.parametrize("owners", ["/docs/ @alice\n", "* \n", "# * @alice\n"])
def test_codeowners_without_maintainers_fails(tree, owners):
    tree.write(".github/CODEOWNERS", owners)
    result = check(tree, "vulnerabilities: []\n")
    assert result.returncode == 1
    assert "no maintainers" in result.stdout


def test_last_star_line_names_the_maintainers(tree):
    tree.write(".github/CODEOWNERS", "* @alice\n* @dora # new owner\n")
    assert check(tree, listing(entry())).returncode == 1
    ok = check(tree, listing(entry(statement=f"{REASON} Approved by @dora")))
    assert ok.returncode == 0, ok.stdout
