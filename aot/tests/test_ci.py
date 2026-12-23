# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# CI tests the delegate against the heliaAOT that users get from the helia-aot extra: the extra is capped while
# heliaAOT's PT2E front end is provisional, so a wider range in CI would test a release users cannot install.

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_ci_installs_the_helia_aot_range_the_extra_allows():
    extra = re.search(r'^helia-aot = \["(helia-aot[^"]+)"\]', (ROOT / "aot" / "pyproject.toml").read_text(), re.M)
    installed = re.findall(r'pip install "(helia-aot[^"]*)"', (ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert extra, "the helia-aot extra moved in aot/pyproject.toml"
    assert installed == [extra.group(1)]


@pytest.mark.parametrize(("ci", "outcome"), [("true", "error"), ("", "skipped")])
def test_ci_fails_rather_than_skips_without_the_heliaaot_front_end(tmp_path, ci, outcome):
    # Off CI the delegate's tests skip without heliaAOT's PT2E front end. CI installs heliaAOT, so there a missing
    # front end (a release without it, or a broken install) has to fail the run, not pass it by skipping every test.
    (tmp_path / "sitecustomize.py").write_text('import sys\nsys.modules["helia_aot.converters.pt2e"] = None\n')
    env = {**os.environ, "CI": ci, "PYTHONPATH": os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--collect-only", "-rs",
         str(ROOT / "aot" / "tests" / "test_helia_aot.py")],
        cwd=ROOT, env=env, capture_output=True, text=True)
    if outcome == "error":
        assert run.returncode not in (0, 5), run.stdout[-2000:]
        assert "helia_aot.converters.pt2e" in run.stdout
    else:
        assert run.returncode in (0, 5), run.stdout[-2000:]
        assert "SKIPPED" in run.stdout


def test_the_package_requires_the_executorch_release_ci_installs():
    # ExecuTorch 1.3.0, the firmware's source pin, has no wheel on PyPI: the package must require the release CI
    # installs and tests against, or pip cannot install helia-torch at all.
    required = re.search(r'^\s*"executorch==([^"]+)",', (ROOT / "aot" / "pyproject.toml").read_text(), re.M)
    installed = re.findall(r"pip install executorch==(\S+)", (ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert required, "the executorch requirement moved in aot/pyproject.toml"
    assert installed == [required.group(1)]


def test_the_package_requires_the_tosa_tools_release_ci_installs():
    # ExecuTorch's Cortex-M passes need tosa_serializer, which ExecuTorch itself requires only in other extras.
    required = re.search(r'^\s*"tosa-tools==([^"]+)",', (ROOT / "aot" / "pyproject.toml").read_text(), re.M)
    installed = re.findall(r"tosa-tools==(\S+)", (ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert required, "aot/pyproject.toml does not require tosa-tools"
    assert installed and set(installed) == {required.group(1)}


def test_the_readme_installs_the_cmsis_nn_bindings_ci_installs():
    # ExecuTorch's Cortex-M backend imports the cmsis_nn Python bindings, which no package on PyPI provides: the
    # README's install steps give the revision CI builds them from.
    pin = re.compile(r'"cmsis_nn @ (git\+https://github\.com/ARM-software/CMSIS-NN\.git@[0-9a-f]{40})"')
    readme = pin.findall((ROOT / "README.md").read_text())
    ci = pin.findall((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert ci, "CI no longer installs cmsis_nn from CMSIS-NN"
    assert readme == ci
