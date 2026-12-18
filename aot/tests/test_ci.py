# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# CI tests the delegate against the heliaAOT that users get from the helia-aot extra: the extra is capped while
# heliaAOT's PT2E front end is provisional, so a wider range in CI would test a release users cannot install.

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_ci_installs_the_helia_aot_range_the_extra_allows():
    extra = re.search(r'^helia-aot = \["(helia-aot[^"]+)"\]', (ROOT / "aot" / "pyproject.toml").read_text(), re.M)
    installed = re.findall(r'pip install "(helia-aot[^"]*)"', (ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert extra, "the helia-aot extra moved in aot/pyproject.toml"
    assert installed == [extra.group(1)]
