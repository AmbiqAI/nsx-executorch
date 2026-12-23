# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# PyTorch's ExportedProgram.module() inserts a guard call_module into the graph it returns unless a file on the
# call stack has `executorch` or `torchao` in its path. Every file does in a checkout or venv under such a folder,
# so CI never saw the guard; from an installed package elsewhere the arm quantizer stopped with
# `ExportPassBaseError: call_module is not supported`. These tests take PyTorch's check out of the picture, as an
# install path without those names would.

import pytest
import torch
import torch.export._unlift as unlift
from ns_tester import ramp_tensor

from nsx_cortex_m import export, quantize


class ConvRelu(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 4, kernel_size=3, padding=1)

    def forward(self, x):
        return torch.relu(self.conv(x))


@pytest.fixture()
def guards_inserted(monkeypatch):
    monkeypatch.setattr(unlift, "_ok_to_generate_guards_fn", lambda: True)


def _inputs():
    return (ramp_tensor(-2, 2, (1, 2, 8, 8)),)


def _call_modules(graph_module):
    return [n.target for n in graph_module.graph.nodes if n.op == "call_module"]


def test_the_guard_is_inserted_when_the_path_check_allows_it(guards_inserted):
    # The premise of the tests below: without check_guards=False, module() adds the guard here.
    exported = torch.export.export(ConvRelu().eval(), _inputs(), strict=True)
    assert _call_modules(exported.module()) == ["_guards_fn"]


@pytest.mark.parametrize("provider", ["arm", "ns"])
def test_export_does_not_depend_on_the_install_path(guards_inserted, provider):
    torch.manual_seed(0)
    result = export(ConvRelu().eval(), _inputs(), kernel_provider=provider)
    assert result.executorch_program is not None
    assert _call_modules(result.edge_module) == []


@pytest.mark.parametrize("provider", ["arm", "ns"])
def test_quantize_does_not_depend_on_the_install_path(guards_inserted, provider):
    torch.manual_seed(0)
    quantized = quantize(ConvRelu().eval(), _inputs(), kernel_provider=provider)
    assert _call_modules(quantized.graph_module) == []
