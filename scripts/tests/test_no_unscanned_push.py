"""No Makefile, script or workflow may push an image that was not scanned."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.y*ml"))
SCAN = "make image-scan-one"
PUSH = re.compile(r"\b(?:docker|podman|buildah|skopeo|crane)\b[^\n]*\b(?:push|copy)\b|--push\b")


def _makefiles_and_scripts() -> list[Path]:
    files = [REPO / "Makefile", REPO / "tensoscope" / "Makefile"]
    for folder in (REPO / "scripts", REPO / ".github" / "scripts"):
        files += [path for path in folder.iterdir() if path.is_file()]
    return files


def _jobs(text: str) -> list[tuple[str, list[dict]]]:
    jobs = yaml.safe_load(text)["jobs"]
    return [(name, job.get("steps", [])) for name, job in jobs.items()]


def unscanned_push(steps: list[dict]) -> str | None:
    """The first step that pushes an image before a scan that can stop it."""
    scanned = False
    for step in steps:
        run = str(step.get("run", ""))
        name = step.get("name", run or step.get("uses"))
        if str(step.get("with", {}).get("push", "false")).lower() != "false":
            return f"{name}: an action pushes the image itself"
        if PUSH.search(run) and not scanned:
            return f"{name}: no scan before the push"
        # `||` could hide a red scan.
        can_stop = "if" not in step and not step.get("continue-on-error") and "||" not in run
        if SCAN in run and can_stop:
            scanned = True
    return None


@pytest.mark.parametrize("path", _makefiles_and_scripts(), ids=lambda p: str(p.relative_to(REPO)))
def test_makefiles_and_scripts_do_not_push_images(path):
    assert not PUSH.search(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflows_scan_before_they_push(path):
    for job, steps in _jobs(path.read_text(encoding="utf-8")):
        assert unscanned_push(steps) is None, f"job {job}"


def test_the_image_workflows_are_covered():
    pushing = {
        path.name
        for path in WORKFLOWS
        for _, steps in _jobs(path.read_text(encoding="utf-8"))
        if any(PUSH.search(str(step.get("run", ""))) for step in steps)
    }
    assert pushing == {"build-tensoscope.yml", "ci-image-ffi.yml", "ci-image.yml"}


SCAN_STEP = {"name": "scan", "run": 'make image-scan-one IMAGE="$ID" FROM=local'}
PUSH_STEP = {"name": "push", "run": "docker push example/image:1"}


@pytest.mark.parametrize(
    "steps",
    [
        [PUSH_STEP],
        [PUSH_STEP, SCAN_STEP],
        [{**SCAN_STEP, "continue-on-error": True}, PUSH_STEP],
        [{**SCAN_STEP, "if": "always()"}, PUSH_STEP],
        [{**SCAN_STEP, "run": SCAN_STEP["run"] + " || true"}, PUSH_STEP],
        [SCAN_STEP, {"name": "action", "uses": "x/y@1", "with": {"push": True}}],
        [{"name": "build", "run": "docker buildx build --push ."}],
    ],
)
def test_an_unscanned_push_is_found(steps):
    assert unscanned_push(steps)


def test_a_push_after_the_scan_is_accepted():
    assert unscanned_push([SCAN_STEP, PUSH_STEP]) is None
