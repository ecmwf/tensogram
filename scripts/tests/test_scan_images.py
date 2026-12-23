"""Behaviour of the image scan, with fake `trivy`, `docker` and `podman`."""

from __future__ import annotations

import datetime
import json
import shutil
import sys
from pathlib import Path

import pytest
from conftest import clean_env, host_asset, trivy_version, write_executable

CI = "eccr.ecmwf.int/tensogram/ci:9.8.7"
CI_FFI = "eccr.ecmwf.int/tensogram/ci-ffi:6.5.4"

# The fake Trivy reads its answer from FAKE_PLAN: the first key that occurs in
# the scanned reference (or in the content of the `--input` archive) wins.
FAKE_TRIVY = """
import json, os, sys
args = sys.argv[1:]
target = args[-1]
if "--input" in args:
    with open(args[args.index("--input") + 1]) as archive:
        target = archive.read()
with open(os.environ["FAKE_LOG"], "a") as log:
    env = sorted(k for k in os.environ if k.startswith("TRIVY_"))
    log.write(json.dumps({"tool": "trivy", "args": args, "target": target, "env": env}) + "\\n")
with open(os.environ["FAKE_PLAN"]) as handle:
    plan = json.load(handle)
answer = next((value for key, value in plan.items() if key and key in target), plan[""])
if "output" in answer:
    with open(args[args.index("--output") + 1], "w") as out:
        out.write(answer["output"])
sys.exit(answer.get("exit", 0))
"""

# Fake docker/podman. FAKE_FAIL is a list of "verb:substring" that must fail.
FAKE_ENGINE = """
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"tool": os.path.basename(sys.argv[0]), "args": args}) + "\\n")
for rule in os.environ.get("FAKE_FAIL", "").split():
    verb, _, part = rule.partition(":")
    if args[0] == verb and part in " ".join(args):
        sys.exit(1)
if args[0] == "build":
    with open(args[args.index("--iidfile") + 1], "w") as iid:
        iid.write("sha256:built-" + args[args.index("--file") + 1])
elif args[0] == "save":
    with open(args[args.index("--output") + 1], "w") as archive:
        archive.write(args[-1])
"""


def vuln(vuln_id: str, severity: str = "HIGH", fixed: str = "2.0", package: str = "libx") -> dict:
    found = {
        "VulnerabilityID": vuln_id,
        "PkgName": package,
        "InstalledVersion": "1.0",
        "Severity": severity,
    }
    if fixed:
        found["FixedVersion"] = fixed
    return found


def report(*vulns: dict, ignored: list[dict] | None = None, **changes) -> dict:
    result = {
        "Class": "os-pkgs",
        "Packages": [{"Name": "libx"}],
        "Vulnerabilities": list(vulns),
    }
    if ignored:
        result["ExperimentalModifiedFindings"] = ignored
    document = {
        "SchemaVersion": 2,
        "Metadata": {
            "OS": {"Family": "alpine", "Name": "3.99"},
            "ImageConfig": {"os": "linux", "architecture": "amd64"},
        },
        "Results": [result],
    }
    document.update(changes)
    return document


def answer(document: dict) -> dict:
    return {"output": json.dumps(document)}


class Fakes:
    def __init__(self, tree, base: Path, engines: tuple[str, ...]) -> None:
        self.tree = tree
        self.bin = base / "bin"
        self.bin.mkdir(parents=True)
        # Only the tools scripts/trivy.sh needs, so that a real docker or
        # podman of this machine is never found.
        for tool in ("bash", "uname"):
            (self.bin / tool).symlink_to(shutil.which(tool))
        for engine in engines:
            write_executable(self.bin / engine, f"#!{sys.executable}\n{FAKE_ENGINE}")
        cache = base / "trivy-cache"
        write_executable(
            cache / trivy_version() / host_asset() / "trivy",
            f"#!{sys.executable}\n{FAKE_TRIVY}",
        )
        self.log = base / "calls.log"
        self.plan_file = base / "plan.json"
        self.env = clean_env(
            PATH=str(self.bin),
            TENSOGRAM_TRIVY_DIR=str(cache),
            FAKE_LOG=str(self.log),
            FAKE_PLAN=str(self.plan_file),
        )
        self.plan({"": answer(report())})

    def plan(self, plan: dict) -> None:
        self.plan_file.write_text(json.dumps(plan))

    def calls(self, tool: str | None = None) -> list[dict]:
        if not self.log.exists():
            return []
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [c for c in calls if tool is None or c["tool"] == tool]

    def one(self, image: str = "example.org/app:1", source: str = "registry"):
        return self.tree.run(
            "scan_images.py",
            "one",
            f"--image={image}",
            f"--from={source}",
            env=self.env,
        )

    def all(self, *args: str):
        return self.tree.run("scan_images.py", "all", *args, env=self.env)


@pytest.fixture
def fakes(tree, tmp_path):
    return Fakes(tree, tmp_path / "fakes", ("docker", "podman"))


def test_image_without_findings_passes(fakes):
    result = fakes.one()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "verdict: PASS" in result.stdout


def test_registry_image_is_read_without_a_container_tool(tree, tmp_path):
    fakes = Fakes(tree, tmp_path / "fakes", ())
    result = fakes.one()
    assert result.returncode == 0, result.stdout + result.stderr
    args = fakes.calls("trivy")[0]["args"]
    assert args[0] == "image"
    assert args[args.index("--image-src") + 1] == "remote"
    assert args[args.index("--platform") + 1] == "linux/amd64"
    assert args[args.index("--ignorefile") + 1] == str(tree.root / ".trivyignore.yaml")
    assert "--config=" in args
    assert args[-1] == "example.org/app:1"


def test_fixable_high_and_critical_findings_fail(fakes):
    fakes.plan(
        {
            "": answer(
                report(
                    vuln("CVE-HIGH", "HIGH", package="alpha"),
                    vuln("CVE-CRIT", "CRITICAL", package="omega"),
                    vuln("CVE-MEDIUM", "MEDIUM"),
                    vuln("CVE-OPEN-1", "CRITICAL", fixed=""),
                    vuln("CVE-OPEN-2", "LOW", fixed=""),
                )
            )
        }
    )
    result = fakes.one()
    out = result.stdout
    assert result.returncode == 1
    assert "verdict: FAIL" in out
    assert "2 HIGH or CRITICAL" in out
    header = next(line for line in out.splitlines() if line.startswith("SEVERITY"))
    assert header.split() == ["SEVERITY", "PACKAGE", "INSTALLED", "FIXED", "ID"]
    assert out.index("CVE-CRIT") < out.index("CVE-HIGH")
    critical = next(line for line in out.splitlines() if "CVE-CRIT" in line)
    assert critical.split() == ["CRITICAL", "omega", "1.0", "2.0", "CVE-CRIT"]
    assert "CVE-MEDIUM" not in out
    assert "with a fix, below HIGH (do not block): MEDIUM 1, LOW 0, UNKNOWN 0" in out
    assert "without a fix (do not block): CRITICAL 1, HIGH 0, MEDIUM 0, LOW 1, UNKNOWN 0" in out


def test_findings_without_a_fix_do_not_block(fakes):
    fakes.plan({"": answer(report(vuln("CVE-OPEN", "CRITICAL", fixed="")))})
    result = fakes.one()
    assert result.returncode == 0, result.stdout
    assert "CRITICAL 1" in result.stdout


def ignored(vuln_id: str, statement: str, status: str = "ignored") -> dict:
    return {"Status": status, "Statement": statement, "Finding": vuln(vuln_id)}


def test_applied_exceptions_are_listed_with_their_end_date(fakes, tree):
    end = datetime.datetime.now(datetime.timezone.utc).date() + datetime.timedelta(days=10)
    statement = "The affected code is never reached here. Approved by @alice"
    tree.exceptions(
        "vulnerabilities:\n"
        f"  - id: CVE-HIDDEN\n    expired_at: {end}\n    statement: {statement}\n"
        f"  - id: CVE-UNUSED\n    expired_at: {end}\n    statement: {statement}\n"
    )
    fakes.plan({"": answer(report(ignored=[ignored("CVE-HIDDEN", statement)]))})
    result = fakes.one()
    assert result.returncode == 0, result.stdout
    applied = result.stdout.split("exceptions applied:")[1]
    assert f"CVE-HIDDEN until {end}" in applied
    assert "CVE-UNUSED" not in applied


@pytest.mark.parametrize("status", ["ignored", "not_affected"])
def test_finding_hidden_without_an_exception_is_an_error(fakes, status):
    fakes.plan({"": answer(report(ignored=[ignored("CVE-HIDDEN", "elsewhere", status)]))})
    result = fakes.one()
    assert result.returncode == 1
    assert "verdict: ERROR" in result.stdout
    assert "verdict: PASS" not in result.stdout


@pytest.mark.parametrize("status", [1, 2, 137])
def test_trivy_failure_is_not_a_pass(fakes, status):
    fakes.plan({"": {"exit": status, "output": json.dumps(report())}})
    result = fakes.one()
    assert result.returncode == 1
    assert "verdict: ERROR" in result.stdout
    assert f"exit status {status}" in result.stdout
    assert "PASS" not in result.stdout


def without_metadata() -> dict:
    document = report()
    del document["Metadata"]
    return document


@pytest.mark.parametrize(
    ("plan", "message"),
    [
        ({}, "unreadable"),
        ({"output": ""}, "unreadable"),
        ({"output": "not json"}, "unreadable"),
        ({"output": "[]"}, "unreadable"),
        ({"output": "{}"}, "unreadable"),
        (answer(report(SchemaVersion=3)), "unreadable"),
        (answer(without_metadata()), "unreadable"),
        (answer(report({"VulnerabilityID": "CVE-X"})), "unreadable"),
        (answer(report(vuln("CVE-X", "SEVERE"))), "unreadable"),
        (answer(report(Results=[])), "no operating system packages"),
        (answer(report(Results=None)), "no operating system packages"),
        (
            answer(report(Results=[{"Class": "os-pkgs", "Packages": []}])),
            "no operating system packages",
        ),
        (
            answer(
                report(
                    Metadata={
                        "OS": {"Family": "alpine"},
                        "ImageConfig": {"os": "linux", "architecture": "arm64"},
                    }
                )
            ),
            "linux/arm64",
        ),
    ],
)
def test_output_that_cannot_be_trusted_is_an_error(fakes, plan, message):
    fakes.plan({"": plan})
    result = fakes.one()
    assert result.returncode == 1, result.stdout
    assert "verdict: ERROR" in result.stdout
    assert message in result.stdout
    assert "Traceback" not in result.stderr


def test_end_of_life_system_is_pointed_out(fakes):
    document = report()
    document["Metadata"]["OS"]["EOSL"] = True
    fakes.plan({"": answer(document)})
    result = fakes.one()
    assert "warning:" in result.stdout
    assert "no longer supported" in result.stdout


def test_trivy_settings_of_the_caller_cannot_narrow_the_scan(fakes):
    fakes.env.update(
        TRIVY_IGNORE_UNFIXED="true",
        TRIVY_SEVERITY="CRITICAL",
        TRIVY_IGNORE_STATUS="fixed",
        TRIVY_SKIP_DB_UPDATE="true",
        TRIVY_CACHE_DIR="/somewhere",
    )
    fakes.one()
    assert fakes.calls("trivy")[0]["env"] == ["TRIVY_CACHE_DIR"]


@pytest.mark.parametrize("image", ["", "--help", "a b"])
def test_bad_image_reference_is_refused(fakes, image):
    result = fakes.one(image)
    assert result.returncode != 0
    assert not fakes.calls()


def test_local_image_is_saved_and_scanned(fakes):
    result = fakes.one("app:dev", "local")
    assert result.returncode == 0, result.stdout + result.stderr
    save = fakes.calls("docker")[0]["args"]
    assert save[0] == "save"
    assert save[-1] == "app:dev"
    scan = fakes.calls("trivy")[0]
    assert "--input" in scan["args"]
    assert scan["target"] == "app:dev"


def test_podman_is_used_when_docker_is_missing(tree, tmp_path):
    fakes = Fakes(tree, tmp_path / "fakes", ("podman",))
    result = fakes.one("app:dev", "local")
    assert result.returncode == 0, result.stdout + result.stderr
    assert fakes.calls("podman")


def test_missing_container_tool_is_an_error(tree, tmp_path):
    fakes = Fakes(tree, tmp_path / "fakes", ())
    result = fakes.one("app:dev", "local")
    assert result.returncode == 1
    assert "docker" in result.stdout
    assert "podman" in result.stdout
    assert "verdict: ERROR" in result.stdout
    assert not fakes.calls("trivy")


def test_local_image_that_does_not_exist_is_an_error(fakes):
    fakes.env["FAKE_FAIL"] = "save:app:gone"
    result = fakes.one("app:gone", "local")
    assert result.returncode == 1
    assert "app:gone" in result.stdout
    assert "verdict: ERROR" in result.stdout
    assert not fakes.calls("trivy")


def test_bad_exceptions_stop_the_scan_before_anything_runs(fakes, tree):
    tree.exceptions("vulnerabilities:\n  - id: CVE-X\n")
    for result in (fakes.one(), fakes.all()):
        assert result.returncode == 1
    assert not fakes.calls()


def test_all_builds_tensoscope_and_reads_the_ci_images(fakes, tree):
    fakes.env["IMAGE"] = "example.org/other:1"
    result = fakes.all()
    assert result.returncode == 0, result.stdout + result.stderr
    builds = [c["args"] for c in fakes.calls("docker") if c["args"][0] == "build"]
    assert len(builds) == 1
    build = builds[0]
    assert build[build.index("--platform") + 1] == "linux/amd64"
    assert build[build.index("--file") + 1] == str(tree.root / "tensoscope/Dockerfile")
    assert build[-1] == str(tree.root)
    assert "--pull" in build
    # A fixed name, so that repeated runs do not pile up unnamed images.
    assert build[build.index("--tag") + 1] == "tensogram-image-scan/tensoscope"
    scans = fakes.calls("trivy")
    assert len(scans) == 3
    assert "--input" in scans[0]["args"]
    assert scans[0]["target"].startswith("sha256:built-")
    assert [s["target"] for s in scans[1:]] == [CI, CI_FFI]
    assert "example.org/other:1" not in fakes.log.read_text()
    assert result.stdout.count("verdict: PASS") >= 3


def test_all_builds_the_ci_images_from_the_tree_when_asked(fakes, tree):
    result = fakes.all("--ci-images", "local")
    assert result.returncode == 0, result.stdout + result.stderr
    builds = [c["args"] for c in fakes.calls("docker") if c["args"][0] == "build"]
    assert [b[-1] for b in builds] == [
        str(tree.root),
        str(tree.root / ".github/ci"),
        str(tree.root / ".github/ci-ffi"),
    ]
    assert all("linux/amd64" in b for b in builds)
    assert all("--input" in s["args"] for s in fakes.calls("trivy"))


@pytest.mark.parametrize("value", ["", "Local", "none"])
def test_unknown_source_of_the_ci_images_is_refused(fakes, value):
    result = fakes.all(f"--ci-images={value}")
    assert result.returncode != 0
    assert not fakes.calls()


@pytest.mark.parametrize(
    "plan",
    [
        {"": answer(report()), "built-": answer(report(vuln("CVE-HIGH")))},
        {"": answer(report()), "built-": {"exit": 1}},
    ],
    ids=["findings", "error"],
)
def test_all_scans_every_image_even_when_the_first_fails(fakes, plan):
    fakes.plan(plan)
    result = fakes.all()
    assert result.returncode == 1
    assert len(fakes.calls("trivy")) == 3
    assert result.stdout.count("verdict: PASS") >= 2


def test_failed_build_is_an_error_and_nothing_stale_is_scanned(fakes):
    fakes.env["FAKE_FAIL"] = "build:tensoscope"
    result = fakes.all()
    assert result.returncode == 1
    assert "verdict: ERROR" in result.stdout
    assert [s["target"] for s in fakes.calls("trivy")] == [CI, CI_FFI]


def test_all_without_a_container_tool_still_scans_the_registry_images(tree, tmp_path):
    fakes = Fakes(tree, tmp_path / "fakes", ())
    result = fakes.all()
    assert result.returncode == 1
    assert "verdict: ERROR" in result.stdout
    assert len(fakes.calls("trivy")) == 2


@pytest.mark.parametrize("text", ["", "\n", "1.0 2.0\n"])
def test_unusable_version_file_is_an_error(fakes, tree, text):
    tree.write(".github/ci/VERSION", text)
    result = fakes.all()
    assert result.returncode == 1
    assert ".github/ci/VERSION" in result.stdout
    assert [s["target"] for s in fakes.calls("trivy")][1:] == [CI_FFI]
