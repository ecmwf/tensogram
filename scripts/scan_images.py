#!/usr/bin/env python3
# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.
"""Scan the project's container images for known security problems with Trivy.

    scan_images.py all [--ci-images registry|local]
    scan_images.py one --image=REF --from=local|registry

A HIGH or CRITICAL finding that has a fix fails the scan. Findings without a fix
are counted and do not block. Exceptions are read from `.trivyignore.yaml`.
Anything that stops an image from being checked is a failure.

Run through `make image-scan` and `make image-scan-one`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import check_scan_exceptions

ROOT = Path(__file__).resolve().parent.parent
TRIVY = ROOT / "scripts" / "trivy.sh"
REGISTRY = "eccr.ecmwf.int/tensogram"
CI_IMAGE_NAMES = ("ci", "ci-ffi")
PLATFORM = "linux/amd64"
SEVERITIES = ("CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN")
BLOCKING = ("CRITICAL", "HIGH")
# Other TRIVY_* variables can hide findings, so they are not passed on.
TRIVY_VARIABLES_KEPT = (
    "TRIVY_CACHE_DIR",
    "TRIVY_USERNAME",
    "TRIVY_PASSWORD",
    "TRIVY_REGISTRY_TOKEN",
)


class ScanError(Exception):
    """An image could not be checked."""


@dataclass(frozen=True)
class Finding:
    severity: str
    package: str
    installed: str
    fixed: str
    vuln_id: str


@dataclass(frozen=True)
class Report:
    findings: list[Finding]
    # (id, end date) of the exceptions that hid at least one finding.
    applied: list[tuple[str, str]]
    warnings: list[str]


@dataclass(frozen=True)
class Image:
    label: str
    # One of `registry`, `local` or `build` (with `context`) is set.
    registry: str | None = None
    local: str | None = None
    build: Path | None = None
    context: Path | None = None


def run(command: list[str], action: str, env: dict[str, str] | None = None) -> None:
    try:
        status = subprocess.run(command, env=env, check=False).returncode
    except OSError as error:
        raise ScanError(f"{action} failed: {error}") from error
    if status != 0:
        raise ScanError(f"{action} failed (exit status {status}); see the messages above")


def container_tool() -> str:
    for tool in ("docker", "podman"):
        if shutil.which(tool):
            return tool
    raise ScanError("no container tool: install docker or podman")


def build_image(dockerfile: Path, context: Path, work: Path) -> str:
    """Build from the tree and return the id of the new image.

    The id, not a tag, is scanned afterwards: a tag could still name an older
    image if the build did not store its result.
    """
    tool = container_tool()
    id_file = work / "image-id"
    command = [
        tool,
        "build",
        "--platform",
        PLATFORM,
        "--pull",
        "--iidfile",
        str(id_file),
    ]
    # A fixed name, so that repeated runs do not pile up unnamed images.
    command += ["--tag", f"tensogram-image-scan/{dockerfile.parent.name}"]
    command += ["--file", str(dockerfile), str(context)]
    run(command, f"{tool} build of {dockerfile.relative_to(ROOT)}")
    try:
        return id_file.read_text().strip()
    except OSError as error:
        raise ScanError(f"{tool} build did not report the image it made: {error}") from error


def save_image(reference: str, work: Path) -> Path:
    tool = container_tool()
    archive = work / "image.tar"
    run(
        [tool, "save", "--output", str(archive), reference],
        f"reading the local image {reference} ({tool} save)",
    )
    return archive


def trivy(image: Image, work: Path) -> object:
    """Scan one image and return Trivy's JSON report."""
    if image.registry:
        target = ["--image-src", "remote", image.registry]
    else:
        reference = image.local or build_image(image.build, image.context, work)
        target = ["--input", str(save_image(reference, work))]
    output = work / "report.json"
    command = [
        str(TRIVY),
        "image",
        "--config=",  # no trivy.yaml from the current folder
        "--scanners",
        "vuln",
        "--ignorefile",
        str(check_scan_exceptions.EXCEPTIONS),
        "--show-suppressed",
        "--list-all-pkgs",
        "--format",
        "json",
        "--output",
        str(output),
        "--platform",
        PLATFORM,
        "--timeout",
        "30m",
        "--no-progress",
        "--disable-telemetry",
        "--skip-version-check",
        *target,
    ]
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("TRIVY_") or key in TRIVY_VARIABLES_KEPT
    }
    run(
        command,
        "Trivy (image not found, registry or database not reachable, or other)",
        env,
    )
    try:
        return json.loads(output.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ScanError(f"unreadable Trivy output: {error}") from error


def applied_exception(suppressed: dict, exceptions: list[dict]) -> list[tuple[str, str]]:
    """The entries of the exceptions file that explain one hidden finding."""
    vuln_id = suppressed["Finding"]["VulnerabilityID"]
    statement = suppressed.get("Statement")
    matches = [e for e in exceptions if e["id"] == vuln_id]
    matches = [e for e in matches if e["statement"] == statement] or matches
    if suppressed["Status"] != "ignored" or not matches:
        raise ScanError(
            f"Trivy hid {vuln_id}, and no exception in "
            f"{check_scan_exceptions.EXCEPTIONS.name} explains it"
        )
    return [(e["id"], str(e["expired_at"])) for e in matches]


def parse_report(data: object, exceptions: list[dict]) -> Report:
    try:
        if data["SchemaVersion"] != 2:
            raise ScanError(f"unreadable Trivy output: schema version {data['SchemaVersion']}")
        metadata = data["Metadata"]
        config = metadata["ImageConfig"]
        platform = f"{config['os']}/{config['architecture']}"
        if platform != PLATFORM:
            raise ScanError(f"the image is {platform}, not {PLATFORM}")
        results = data.get("Results") or []
        system = metadata.get("OS")
        if not system or not any(r["Class"] == "os-pkgs" and r.get("Packages") for r in results):
            raise ScanError("no operating system packages found: the image cannot be checked")

        findings: list[Finding] = []
        applied: set[tuple[str, str]] = set()
        for result in results:
            for found in result.get("Vulnerabilities") or []:
                finding = Finding(
                    severity=found["Severity"],
                    package=found["PkgName"],
                    installed=found["InstalledVersion"],
                    fixed=found.get("FixedVersion", ""),
                    vuln_id=found["VulnerabilityID"],
                )
                if finding.severity not in SEVERITIES:
                    raise ScanError(f"unreadable Trivy output: severity {finding.severity!r}")
                findings.append(finding)
            for suppressed in result.get("ExperimentalModifiedFindings") or []:
                applied.update(applied_exception(suppressed, exceptions))

        warnings = []
        if system.get("EOSL"):
            warnings.append(
                f"{system.get('Family')} {system.get('Name')} is no longer supported: "
                "newer problems may be missing from this result"
            )
        return Report(findings, sorted(applied), warnings)
    except (KeyError, TypeError, AttributeError) as error:
        raise ScanError(f"unreadable Trivy output: {error!r}") from error


def counts(findings: list[Finding], severities: tuple[str, ...]) -> str:
    count = Counter(finding.severity for finding in findings)
    return ", ".join(f"{severity} {count[severity]}" for severity in severities)


def print_report(report: Report) -> list[Finding]:
    """Print the findings and return those that block."""
    fixable = [f for f in report.findings if f.fixed]
    blocking = sorted(
        (f for f in fixable if f.severity in BLOCKING),
        key=lambda f: (SEVERITIES.index(f.severity), f.package, f.vuln_id),
    )
    if blocking:
        rows = [("SEVERITY", "PACKAGE", "INSTALLED", "FIXED", "ID")]
        rows += [(f.severity, f.package, f.installed, f.fixed, f.vuln_id) for f in blocking]
        widths = [max(map(len, column)) for column in zip(*rows)]
        for row in rows:
            print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    lower = tuple(s for s in SEVERITIES if s not in BLOCKING)
    print(f"with a fix, below HIGH (do not block): {counts(fixable, lower)}")
    without = [f for f in report.findings if not f.fixed]
    print(f"without a fix (do not block): {counts(without, SEVERITIES)}")
    if report.applied:
        listed = ", ".join(f"{vuln_id} until {end}" for vuln_id, end in report.applied)
        print(f"exceptions applied: {listed}")
    for warning in report.warnings:
        print(f"warning: {warning}")
    return blocking


def scan(image: Image, exceptions: list[dict]) -> str:
    """Scan one image, print the result and return the verdict line."""
    print(f"\n=== {image.label} ===", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="image-scan-") as work:
            report = parse_report(trivy(image, Path(work)), exceptions)
    except ScanError as error:
        verdict = f"verdict: ERROR {image.label}: {error}"
    else:
        blocking = print_report(report)
        if blocking:
            verdict = (
                f"verdict: FAIL {image.label}: "
                f"{len(blocking)} HIGH or CRITICAL finding(s) with a fix"
            )
        else:
            verdict = f"verdict: PASS {image.label}: no HIGH or CRITICAL finding with a fix"
    print(verdict, flush=True)
    return verdict


def published_image(name: str) -> Image:
    version_file = ROOT / ".github" / name / "VERSION"
    try:
        tag = version_file.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ScanError(f"cannot read {version_file.relative_to(ROOT)}: {error}") from error
    if not re.fullmatch(r"\w[\w.-]*", tag, re.ASCII):
        raise ScanError(f"{version_file.relative_to(ROOT)} does not hold an image tag: {tag!r}")
    reference = f"{REGISTRY}/{name}:{tag}"
    return Image(reference, registry=reference)


def scan_all(ci_images: str, exceptions: list[dict]) -> list[str]:
    verdicts = [
        scan(
            Image(
                "tensoscope (built from tensoscope/Dockerfile)",
                build=ROOT / "tensoscope" / "Dockerfile",
                context=ROOT,
            ),
            exceptions,
        )
    ]
    for name in CI_IMAGE_NAMES:
        folder = ROOT / ".github" / name
        if ci_images == "local":
            label = f"{name} (built from .github/{name}/Dockerfile)"
            image = Image(label, build=folder / "Dockerfile", context=folder)
        else:
            try:
                image = published_image(name)
            except ScanError as error:
                verdicts.append(f"verdict: ERROR {name}: {error}")
                print(f"\n{verdicts[-1]}", flush=True)
                continue
        verdicts.append(scan(image, exceptions))
    print("\n=== summary ===")
    print("\n".join(verdicts))
    return verdicts


def image_reference(value: str) -> str:
    # A leading `-` would be read as an option by Trivy, docker or podman.
    if not value or value.startswith("-") or any(c.isspace() for c in value):
        raise argparse.ArgumentTypeError(f"not an image reference: {value!r}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan container images with Trivy.")
    commands = parser.add_subparsers(dest="command", required=True)
    every = commands.add_parser("all", help="the three images of the project")
    every.add_argument("--ci-images", choices=("registry", "local"), default="registry")
    one = commands.add_parser("one", help="one image")
    one.add_argument("--image", type=image_reference, required=True)
    one.add_argument("--from", dest="source", choices=("local", "registry"), required=True)
    args = parser.parse_args()

    # The build tools and Trivy write to the same terminal: keep the order.
    sys.stdout.reconfigure(line_buffering=True)
    exceptions, valid = check_scan_exceptions.check()
    if not valid:
        print("image scan: nothing was scanned: fix the exceptions first")
        return 1

    if args.command == "all":
        verdicts = scan_all(args.ci_images, exceptions)
    else:
        verdicts = [scan(Image(args.image, **{args.source: args.image}), exceptions)]
    return 0 if all(v.startswith("verdict: PASS ") for v in verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())
