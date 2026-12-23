# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# helia-aot delegate: partitioning, the delegate blob, and per-operator
# bit-exactness of heliaAOT-generated code against ExecuTorch's reference
# kernels.
#
# The bit-exact tests export each model twice from one quantized program --
# delegated to heliaAOT (generated for apollo4p_evb) and not delegated -- then
# compile the generated module with ns-cmsis-nn on the host, where its kernels
# take their portable C paths, and compare its int8 outputs with the reference
# kernels' byte for byte.
# CMSIS-NN's portable and MVE kernels are bit-exact by design; the on-device
# check of the MVE build is firmware-side.
#
# Needs: helia-aot, a host C compiler, and NSX_EXECUTORCH_TEST_NS_CMSIS_NN_ROOT
# pointing at an ns-cmsis-nn >= 7.47.0 checkout (the bit-exact tests skip
# otherwise).

import copy
import json
import operator
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

# The delegate needs heliaAOT's PT2E front end (heliaAOT 1.14 and later); without it these
# tests skip, except in CI (CI set), which installs heliaAOT: there a missing front end fails
# the run. test_helia_aot_runtime.py holds the tests that need no heliaAOT.
if os.environ.get("CI"):
    import helia_aot.converters.pt2e  # noqa: F401
else:
    pytest.importorskip("helia_aot.converters.pt2e")

from executorch.backends.cortex_m.target_config import CortexM, CortexMTargetConfig  # noqa: E402
from helia_aot.converters.pt2e.graph import dim_order  # noqa: E402

from nsx_cortex_m.export import export, quantize  # noqa: E402
from nsx_cortex_m.helia_aot import (  # noqa: E402
    BACKEND_ID,
    DelegateBlob,
    HeliaAotOptions,
    IoTensor,
    ModuleSettingsError,
    NotFullyDelegableError,
    TensorContract,
    compile_model,
)
from nsx_cortex_m.helia_aot.blob import SCALAR_TYPES  # noqa: E402
from nsx_cortex_m.manifest import build_manifest  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HOST_MAIN = Path(__file__).resolve().parent / "helia_aot_host" / "host_main.c"
STANDALONE_MAIN = Path(__file__).resolve().parent / "helia_aot_host" / "standalone_main.c"
TARGET = CortexMTargetConfig(cpu=CortexM.M55)


def _cl(*shape):
    return torch.randn(*shape).to(memory_format=torch.channels_last)


class Fn(torch.nn.Module):
    def __init__(self, fn, **modules):
        super().__init__()
        self.fn = fn
        self.mods = torch.nn.ModuleDict(modules)

    def forward(self, *x):
        return self.fn(self.mods, *x)


class LayerScale(torch.nn.Module):
    """A learned per-channel scale, as in ConvNeXt's layer scale."""

    def __init__(self, channels):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.rand(1, channels, 1, 1) + 0.5)


class DsCnn(torch.nn.Module):
    """MLPerf Tiny KWS DS-CNN."""

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Conv2d(1, 64, (10, 4), stride=2, padding=(5, 1))
        self.dw = torch.nn.ModuleList(torch.nn.Conv2d(64, 64, 3, padding=1, groups=64) for _ in range(4))
        self.pw = torch.nn.ModuleList(torch.nn.Conv2d(64, 64, 1) for _ in range(4))
        self.pool = torch.nn.AvgPool2d((25, 5))
        self.fc = torch.nn.Linear(64, 12)

    def forward(self, x):
        x = torch.relu(self.stem(x))
        for dw, pw in zip(self.dw, self.pw):
            x = torch.relu(pw(torch.relu(dw(x))))
        return self.fc(self.pool(x).flatten(1))


F = torch.nn.functional
# The cases' weights and example inputs are drawn here, at import: seeded, so a failure can be reproduced.
torch.manual_seed(0)
CASES = {
    # convolutions and matmuls
    "conv3x3_relu": (Fn(lambda m, x: torch.relu(m["c"](x)), c=torch.nn.Conv2d(8, 16, 3, padding=1)), (_cl(1, 8, 9, 7),)),
    "conv_stride2": (Fn(lambda m, x: m["c"](x), c=torch.nn.Conv2d(4, 8, 3, stride=2, padding=1)), (_cl(1, 4, 10, 10),)),
    "conv1x1": (Fn(lambda m, x: m["c"](x), c=torch.nn.Conv2d(16, 32, 1)), (_cl(1, 16, 5, 5),)),
    "conv_small_cin": (Fn(lambda m, x: torch.relu(m["c"](x)), c=torch.nn.Conv2d(1, 16, (10, 4), stride=2, padding=(5, 1))),
                       (_cl(1, 1, 49, 10),)),
    "depthwise3x3": (Fn(lambda m, x: torch.relu(m["c"](x)), c=torch.nn.Conv2d(32, 32, 3, padding=1, groups=32)),
                     (_cl(1, 32, 12, 12),)),
    "depthwise_mult2": (Fn(lambda m, x: m["c"](x), c=torch.nn.Conv2d(8, 16, 3, padding=1, groups=8)), (_cl(1, 8, 6, 6),)),
    # padding LiteRT has no name for (neither SAME nor VALID): stated by its pads alone
    "conv5x5_pad1": (Fn(lambda m, x: m["c"](x), c=torch.nn.Conv2d(4, 8, 5, padding=1)), (_cl(1, 4, 8, 8),)),
    "transpose_conv": (Fn(lambda m, x: m["c"](x), c=torch.nn.ConvTranspose2d(4, 8, 3, stride=2, padding=1)),
                       (_cl(1, 4, 5, 5),)),
    "linear": (Fn(lambda m, x: m["l"](x), l=torch.nn.Linear(32, 10)), (torch.randn(1, 32),)),
    "bmm": (Fn(lambda m, a, b: torch.bmm(a, b)), (torch.randn(1, 6, 8), torch.randn(1, 8, 5))),
    # elementwise
    "add": (Fn(lambda m, a, b: a + b), (_cl(1, 8, 4, 4), _cl(1, 8, 4, 4))),
    "sub": (Fn(lambda m, a, b: a - b), (_cl(1, 8, 4, 4), _cl(1, 8, 4, 4))),
    "mul": (Fn(lambda m, a, b: a * b), (_cl(1, 8, 4, 4), _cl(1, 8, 4, 4))),
    "maximum": (Fn(lambda m, a, b: torch.maximum(a, b)), (_cl(1, 8, 4, 4), _cl(1, 8, 4, 4))),
    "minimum": (Fn(lambda m, a, b: torch.minimum(a, b)), (_cl(1, 8, 4, 4), _cl(1, 8, 4, 4))),
    # broadcasting: each operand must be laid out like the (channels_last) result
    "layer_scale": (
        Fn(lambda m, x: m["c"](x) * m["s"].scale, c=torch.nn.Conv2d(8, 8, 1), s=LayerScale(8)),
        (_cl(1, 8, 4, 5),),
    ),
    "add_channel_bias": (Fn(lambda m, a, b: a + b), (_cl(1, 8, 4, 5), torch.randn(8, 1, 1))),
    "add_width_broadcast": (Fn(lambda m, a, b: a + b), (_cl(1, 8, 4, 5), torch.randn(5))),
    "add_lower_rank_left": (Fn(lambda m, a, b: a + b), (torch.randn(8), torch.randn(3, 8))),
    # activations
    "relu": (Fn(lambda m, x: torch.relu(x)), (_cl(1, 8, 4, 4),)),
    "relu6": (Fn(lambda m, x: F.relu6(x)), (_cl(1, 8, 4, 4),)),
    "leaky_relu": (Fn(lambda m, x: F.leaky_relu(x, 0.1)), (_cl(1, 8, 4, 4),)),
    "hardswish": (Fn(lambda m, x: F.hardswish(x)), (_cl(1, 8, 4, 4),)),
    "softmax": (Fn(lambda m, x: torch.softmax(x, -1)), (torch.randn(1, 12),)),
    # pooling, reductions, data movement
    "max_pool": (Fn(lambda m, x: F.max_pool2d(x, 2)), (_cl(1, 8, 8, 8),)),
    "avg_pool": (Fn(lambda m, x: F.avg_pool2d(x, 2)), (_cl(1, 8, 8, 8),)),
    "avg_pool_padded": (Fn(lambda m, x: F.avg_pool2d(x, 3, 1, 1)), (_cl(1, 8, 8, 8),)),
    "max_pool_padded": (Fn(lambda m, x: F.max_pool2d(x, 2, 2, padding=1)), (_cl(1, 8, 6, 6),)),
    "mean": (Fn(lambda m, x: x.mean(dim=(2, 3), keepdim=True)), (torch.randn(1, 8, 4, 4),)),
    # global average pooling of a channels_last tensor: PyTorch's result is contiguous
    "mean_channels_last": (Fn(lambda m, x: x.mean(dim=(2, 3), keepdim=True)), (_cl(1, 8, 4, 4),)),
    "pad": (Fn(lambda m, x: F.pad(x, (1, 1, 2, 0))), (_cl(1, 8, 4, 4),)),
    "transpose": (Fn(lambda m, x: x.permute(0, 2, 1)), (torch.randn(1, 6, 10),)),
    "flatten_linear": (Fn(lambda m, x: m["l"](x.flatten(1)), l=torch.nn.Linear(8, 4)), (_cl(1, 8, 1, 1),)),
    # two outputs of one size, returned in the reverse of the order they are computed in: a module that swapped
    # its outputs, or a contract matched in producer order, would fail here
    "two_outputs_reversed": (Fn(lambda m, x: (lambda a: (torch.relu(m["b"](x)), a))(m["a"](x)),
                                a=torch.nn.Conv2d(4, 8, 3, padding=1), b=torch.nn.Conv2d(4, 8, 1)),
                             (_cl(1, 4, 6, 6),)),
    # a whole model
    "kws_ds_cnn": (DsCnn(), (_cl(1, 1, 49, 10),)),
}


def _quantized(model, inputs, seed=0):
    torch.manual_seed(seed)
    calibration = [tuple(torch.randn_like(x).to(memory_format=torch.channels_last if x.dim() == 4 and
                                                  x.is_contiguous(memory_format=torch.channels_last) else
                                                  torch.contiguous_format) for x in inputs) for _ in range(8)]
    return quantize(model.eval(), inputs, kernel_provider="ns", calibration_samples=calibration)


def _host_options(out_dir: Path) -> HeliaAotOptions:
    # Generated for apollo4p_evb and compiled on the host, where ns-cmsis-nn takes its portable C paths.
    return HeliaAotOptions(output_dir=out_dir, platform="apollo4p_evb")


def _delegated(quantized, inputs, out_dir: Path):
    return export(quantized, inputs, kernel_provider="ns", target_config=TARGET, helia_aot=_host_options(out_dir))


def test_a_module_name_too_long_for_the_runtime_leaves_no_module_behind(tmp_path):
    # The runtime reads names of up to 63 bytes. <prefix>_<10-hex digest>_<partition> passes 63 at a 50-byte prefix:
    # the export fails, and does so before heliaAOT writes the module.
    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    opts = HeliaAotOptions(output_dir=tmp_path, platform="apollo4p_evb", module_prefix="p" * 60)
    with pytest.raises(Exception, match="shorter module_prefix"):
        export(quantized, inputs, kernel_provider="ns", target_config=TARGET, helia_aot=opts)
    assert not [p for p in tmp_path.iterdir() if p.is_dir()], "no module directory is left"


def _boundaries(result):
    """(input quantize nodes in input order, output dequantize nodes in output order) of a delegated program."""
    ep = result.executorch_program.exported_program()
    graph = ep.graph_module.graph
    user_inputs = [s.arg.name for s in ep.graph_signature.input_specs if s.kind.name == "USER_INPUT"]
    by_name = {n.name: n for n in graph.nodes}
    q_nodes = []
    for name in user_inputs:
        users = [u for u in by_name[name].users if "quantize_per_tensor" in str(u.target)]
        assert len(users) == 1, f"input {name} is not quantized once"
        q_nodes.append(users[0])
    out = next(n for n in graph.nodes if n.op == "output")
    dq_nodes = list(out.args[0])
    return q_nodes, dq_nodes


def _delegate_order(q_nodes, dq_nodes):
    """The program's quantize and dequantize boundary nodes, reordered as the one delegate takes and returns them.

    The program's inputs and outputs need not be in the delegate's order: a delegate returns its outputs in the
    order its partition computes them, and the program picks each with a getitem. The module's buffers, and so the
    host runner's files, follow the delegate."""
    (call,) = {dq.args[0].args[0] for dq in dq_nodes}
    assert "executorch_call_delegate" in str(call.target), call.target
    outputs = [None] * len(dq_nodes)
    for dq in dq_nodes:
        getitem = dq.args[0]
        assert getitem.target is operator.getitem, getitem.target
        outputs[getitem.args[1]] = dq
    arguments = list(call.args[1:])
    inputs = sorted(q_nodes, key=arguments.index)
    assert None not in outputs and len(inputs) == len(arguments)
    return inputs, outputs


def _blobs(result) -> list[DelegateBlob]:
    program = result.executorch_program._emitter_output.program
    plan = program.execution_plan[0]
    blobs = []
    for d in plan.delegates:
        assert d.id == BACKEND_ID
        blobs.append(DelegateBlob.unpack(bytes(program.backend_delegate_data[d.processed.index].data)))
    return blobs


# -- unit tests -----------------------------------------------------------------------------------------------


def test_a_dequantize_shared_by_an_operator_and_the_output_keeps_the_output(tmp_path):
    # PT2E gives each consumer its own dequantize, but a program from elsewhere can share one between an operator and
    # a model output. Saved and loaded, the output is its last consumer; duplicate_dequantizes() must leave the output
    # on the original, which the program's signature names, or to_backend() refuses the program.
    import torchao.quantization.pt2e  # noqa: F401  (registers quantized_decomposed for torch.export.load)

    from nsx_cortex_m.helia_aot.partitioner import merge_dequantizes

    class ConvAndOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Conv2d(4, 4, 1)
            self.b = torch.nn.Conv2d(4, 4, 1)

        def forward(self, x):
            y = self.a(x)
            return self.b(y), y

    torch.manual_seed(0)
    inputs = (torch.randn(1, 4, 6, 6).to(memory_format=torch.channels_last),)
    quantized = _quantized(ConvAndOutput().eval(), inputs)
    assert merge_dequantizes(quantized.graph_module) == 1
    torch.export.save(quantized, tmp_path / "shared.pt2")
    shared = torch.export.load(tmp_path / "shared.pt2")
    result = export(shared, inputs, kernel_provider="ns",
                    helia_aot=HeliaAotOptions(output_dir=tmp_path / "modules", platform="apollo4p_evb"))
    assert "executorch_call_delegate" in result.edge_ops


def test_a_partition_with_a_float_boundary_is_not_a_delegate(tmp_path):
    # Lowered directly, without the partitioner, the program takes and returns float tensors. heliaAOT would
    # import it (its int8 boundary is inside), but the runtime copies the ExecuTorch tensors as they are.
    from executorch.exir import to_edge
    from nsx_cortex_m.helia_aot.backend import HeliaAotBackend
    from nsx_cortex_m.helia_aot.codegen import ProgramSource, compile_specs_for

    model = Fn(lambda m, x: m["c"](x), c=torch.nn.Conv2d(4, 8, 1))
    inputs = (_cl(1, 4, 6, 6),)
    edge = to_edge(_quantized(model, inputs)).exported_program()
    saved = tmp_path / "model.pt2"
    saved.write_bytes(b"the saved program")  # heliaAOT reads the file for its digest
    specs = compile_specs_for(HeliaAotOptions(output_dir=tmp_path), ProgramSource(saved))
    with pytest.raises(ValueError, match="is torch.float32, not int8"):
        HeliaAotBackend.preprocess(edge, specs)
    assert [p.name for p in tmp_path.iterdir()] == ["model.pt2"]  # refused before heliaAOT wrote a module


def test_the_lowering_report_says_what_the_firmware_must_link(tmp_path):
    from nsx_cortex_m.manifest import lowering_report

    model = Fn(lambda m, x: m["c"](x), c=torch.nn.Conv2d(4, 8, 1))
    inputs = (_cl(1, 4, 6, 6),)
    result = _delegated(_quantized(model, inputs), inputs, tmp_path)
    manifest = build_manifest(result, result.executorch_program.buffer, "ns")
    report = lowering_report(manifest)
    (blob,) = _blobs(result)
    assert "NSX_EXECUTORCH_ENABLE_HELIA_AOT=ON" in report and blob.module in report
    assert "NSX_EXECUTORCH_HELIA_AOT_MAX_MODELS" not in report
    manifest["helia_aot_modules"] = [{"module": f"haot_{i}"} for i in range(9)]
    assert "NSX_EXECUTORCH_HELIA_AOT_MAX_MODELS=9" in lowering_report(manifest)


def test_kws_is_fully_delegated(tmp_path):
    model, inputs = CASES["kws_ds_cnn"]
    result = _delegated(_quantized(model, inputs), inputs, tmp_path)
    manifest = build_manifest(result, result.executorch_program.buffer, "ns")
    # Only the float<->int8 conversions stay in ExecuTorch.
    assert manifest["operators"]["cortex_m"] == ["cortex_m::dequantize_per_tensor.out",
                                                 "cortex_m::quantize_per_tensor.out"]
    assert manifest["operators"]["cortex_m_ns"] == [] and manifest["operators"]["portable"] == []
    assert manifest["requires_helia_aot"] is True
    (blob,) = _blobs(result)
    assert [d["module"] for d in manifest["helia_aot_modules"]] == [blob.module]
    assert blob.inputs == (TensorContract(1, 490),) and blob.outputs == (TensorContract(1, 12),)
    module = tmp_path / blob.module
    assert (module / "nsx-module.yaml").is_file()
    assert (module / "et" / f"{blob.module}_et_registration.c").is_file()
    assert "target_sources(" in (module / "CMakeLists.txt").read_text()


def test_int8_io_hands_the_delegate_the_programs_own_int8_boundary(tmp_path):
    # int8_io rewrites the boundary before partitioning; the program must still verify in to_backend().
    model, inputs = CASES["kws_ds_cnn"]
    opts = HeliaAotOptions(output_dir=tmp_path, platform="apollo4p_evb")
    result = export(_quantized(model, inputs), inputs, kernel_provider="ns", target_config=TARGET,
                    int8_io=True, helia_aot=opts)
    ops = build_manifest(result, result.executorch_program.buffer, "ns")["operators"]
    assert ops == {"cortex_m": [], "cortex_m_ns": [], "portable": []}
    (blob,) = _blobs(result)
    assert blob.inputs == (TensorContract(1, 490),) and blob.outputs == (TensorContract(1, 12),)
    assert len(result.io_qparams["inputs"]) == 1 and len(result.io_qparams["outputs"]) == 1


def test_extra_settings_reach_heliaaot(tmp_path):
    # The backend rebuilds its options from the compile specs (test_helia_aot_runtime.py checks the round trip).
    model, inputs = CASES["conv1x1"]
    with pytest.raises(ValueError, match="unknown key 'no_such_setting'"):
        export(_quantized(model, inputs), inputs, kernel_provider="ns", target_config=TARGET,
               helia_aot=HeliaAotOptions(output_dir=tmp_path, extra={"no_such_setting": 1}))


def _conv_sigmoid_conv():
    # A float sigmoid between two quantized convolutions: aten.sigmoid has no AIR mapping (nor a cortex_m
    # kernel), so it runs on the portable float kernel between dequantize and quantize.
    model = Fn(lambda m, x: m["b"](torch.sigmoid(m["a"](x))), a=torch.nn.Conv2d(4, 8, 1), b=torch.nn.Conv2d(8, 8, 1))
    return model, (_cl(1, 4, 6, 6),)


def test_unsupported_ops_stay_in_executorch(tmp_path):
    # The convolutions on either side are delegated; the sigmoid and its float conversions are not.
    model, inputs = _conv_sigmoid_conv()
    result = _delegated(_quantized(model, inputs), inputs, tmp_path)
    assert len(_blobs(result)) == 2
    ops = build_manifest(result, result.executorch_program.buffer, "ns")["operators"]
    assert any("sigmoid" in op for op in ops["portable"]), ops
    assert not any("conv" in op for op in ops["cortex_m"] + ops["cortex_m_ns"] + ops["portable"]), ops


def test_a_partition_heliaaot_refuses_at_its_boundary_gives_up_only_the_refused_group(tmp_path):
    # A zero pad is an alias: with both the convolution's result and the pad's leaving one partition, its two
    # outputs would be one int8 tensor, which a heliaAOT module cannot return twice. The pad stays in ExecuTorch;
    # the convolution is still delegated.
    model = Fn(lambda m, x: (lambda y: (torch.sigmoid(y), F.pad(y, (0, 0, 0, 0))))(m["c"](x)),
               c=torch.nn.Conv2d(4, 8, 1))
    inputs = (_cl(1, 4, 6, 6),)
    result = _delegated(_quantized(model, inputs), inputs, tmp_path)
    (blob,) = _blobs(result)
    assert blob.inputs == (TensorContract(1, 144),) and blob.outputs == (TensorContract(1, 288),)
    ops = build_manifest(result, result.executorch_program.buffer, "ns")["operators"]
    assert "cortex_m::pad.out" in ops["cortex_m"] and "cortex_m::quantized_conv2d.out" not in ops["cortex_m"]


def test_a_module_prefix_that_is_not_an_identifier_writes_nothing(tmp_path):
    # The prefix names files in output_dir: one that is not a C identifier (here a path) is refused before anything
    # is written, inside output_dir or out of it.
    out = tmp_path / "modules"
    with pytest.raises(ValueError, match="module_prefix"):
        HeliaAotOptions(output_dir=out, module_prefix="../escaped")
    assert not tmp_path.joinpath("escaped").exists() and not out.exists()


def test_a_module_rebuilt_with_other_settings_is_refused(tmp_path):
    # A module's name comes from the program alone. Exporting the same program into the same directory for another
    # platform would replace the module the first PTE was exported against: refused, and the module is left as is.
    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)

    def delegated(platform):
        opts = HeliaAotOptions(output_dir=tmp_path, platform=platform)
        return export(quantized, inputs, kernel_provider="ns", target_config=TARGET, helia_aot=opts)

    (blob,) = _blobs(delegated("apollo4p_evb"))
    module = tmp_path / blob.module
    before = {p.relative_to(module): p.read_bytes() for p in module.rglob("*") if p.is_file()}
    with pytest.raises(ModuleSettingsError, match="apollo4p_evb"):
        delegated("apollo510_evb")
    after = {p.relative_to(module): p.read_bytes() for p in module.rglob("*") if p.is_file()}
    assert after == before, "the first export's module is unchanged"
    # The same settings again rebuild it in place.
    delegated("apollo4p_evb")


def test_the_trial_cut_gives_each_partition_its_own_copy_of_a_shared_constant(tmp_path, monkeypatch):
    # to_backend() copies a constant that partitions share into each of them before cutting them out. The trial
    # cut that decides what heliaAOT accepts must do the same, or the constant becomes a partition input and
    # heliaAOT refuses a partition that real lowering would compile. Quantization gives each convolution its own
    # weight, so the test points the second convolution at the first one's (both 4 x 4 x 1 x 1) in the program
    # the trial cuts.
    import copy

    from nsx_cortex_m.helia_aot import partitioner

    trial = partitioner._refused_partitions
    refused = {}

    def with_a_shared_weight(exported_program, partitions, weights):
        tensors = (*exported_program.state_dict.values(), *exported_program.constants.values())
        shared = copy.deepcopy(exported_program, {id(t): t for t in tensors})
        nodes = list(shared.graph_module.graph.nodes)
        first, second = (
            next(n for n in nodes if n.name in names and "dequantize_per_channel" in str(n.target)
                 and n.args[0].op == "placeholder")
            for names in partitions[:2])
        second.replace_input_with(second.args[0], first.args[0])
        shared.graph_module.recompile()
        refused.update(trial(shared, partitions, weights))
        return trial(exported_program, partitions, weights)

    monkeypatch.setattr(partitioner, "_refused_partitions", with_a_shared_weight)
    model = Fn(lambda m, x: m["b"](torch.sigmoid(m["a"](x))), a=torch.nn.Conv2d(4, 4, 1), b=torch.nn.Conv2d(4, 4, 1))
    inputs = (_cl(1, 4, 6, 6),)
    _delegated(_quantized(model, inputs), inputs, tmp_path)
    assert refused == {}


@pytest.mark.skipif(os.name == "nt", reason="probes the lock with fcntl")
def test_a_module_is_locked_from_the_settings_check_until_its_settings_are_written(tmp_path, monkeypatch):
    # Two exports of one program into one directory both name its modules the same. Each holds the module's lock
    # from checking the settings it was built with until it has written its own, so the second checks against
    # what the first wrote instead of both passing the check and writing over each other.
    import fcntl

    from nsx_cortex_m.helia_aot import codegen

    held = []

    def locked(name):
        with open(tmp_path / f".{name}.lock", "a+b") as other:  # another open file: flock does not share with it
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(other, fcntl.LOCK_UN)
            return False

    check, register = codegen._check_settings, codegen._write_registration

    def checking(module_dir, name, options):
        held.append(("check", locked(name)))
        return check(module_dir, name, options)

    def registering(module_dir, name, *args):
        held.append(("register", locked(name)))
        return register(module_dir, name, *args)

    monkeypatch.setattr(codegen, "_check_settings", checking)
    monkeypatch.setattr(codegen, "_write_registration", registering)
    model, inputs = CASES["conv3x3_relu"]
    (blob,) = _blobs(_delegated(_quantized(model, inputs), inputs, tmp_path))
    assert held == [("check", True), ("register", True)]
    assert not locked(blob.module), "released once the module is written"


def test_the_debug_program_is_written_beside_its_name_and_moved_in(tmp_path, monkeypatch):
    # Exports of one model into one directory share <prefix>_<digest>.debug.pt2, and its bytes differ from one
    # export to the next. Each export writes it in its own staging directory and moves it in whole, so another
    # export never sees, or adds to, a half-written archive.
    saves = []
    real_save = torch.export.save

    def saving(program, path, *args, **kwargs):
        saves.append(Path(path))
        return real_save(program, path, *args, **kwargs)

    monkeypatch.setattr(torch.export, "save", saving)
    model, inputs = CASES["conv3x3_relu"]
    opts = HeliaAotOptions(output_dir=tmp_path, platform="apollo4p_evb", debug_program=True)
    export(_quantized(model, inputs), inputs, kernel_provider="ns", target_config=TARGET, helia_aot=opts)
    (debug,) = tmp_path.glob("*.debug.pt2")
    assert torch.export.load(debug) is not None
    assert saves and all(path.parent != tmp_path for path in saves), saves


def test_each_partition_is_named_by_the_saved_program(tmp_path):
    # The quantized program is saved next to the modules; each partition's module name and heliaAOT plan name it by
    # that file's SHA-256 and the partition's index, so the plan records which program each module came from.
    import hashlib
    import json

    # The sigmoid has no int8 form, so the convolutions around it are two partitions.
    model = Fn(lambda m, x: m["b"](torch.sigmoid(m["a"](x))),
               a=torch.nn.Conv2d(4, 8, 3, padding=1), b=torch.nn.Conv2d(8, 8, 1))
    inputs = (_cl(1, 4, 6, 6),)
    result = _delegated(_quantized(model, inputs), inputs, tmp_path)
    (saved,) = tmp_path.glob("haot_*.pt2")
    digest = hashlib.sha256(saved.read_bytes()).hexdigest()
    assert saved.name == f"haot_{digest[:10]}.pt2"
    assert torch.export.load(saved) is not None  # the program itself, which loads
    blobs = sorted(_blobs(result), key=lambda blob: blob.module)
    modules = [blob.module for blob in blobs]
    assert modules == [f"haot_{digest[:10]}_0", f"haot_{digest[:10]}_1"]
    # Numbered in graph order: partition 0 is the first convolution (4 x 6 x 6 in), 1 the second (8 x 6 x 6 in).
    assert [blob.inputs for blob in blobs] == [(TensorContract(1, 144),), (TensorContract(1, 288),)]
    for index, module in enumerate(modules):
        plan = json.loads((tmp_path / module / f"{module}_plan.json").read_text())
        assert plan["model"] == {"file": saved.name, "sha256": digest, "subgraph": index}


def _seeded_conv(seed):
    torch.manual_seed(seed)
    return Fn(lambda m, x: torch.relu(m["c"](x)), c=torch.nn.Conv2d(4, 8, 3, padding=1)), (_cl(1, 4, 6, 6),)


def _export_into(directory, seed, **options):
    model, inputs = _seeded_conv(seed)
    opts = HeliaAotOptions(output_dir=directory, platform="apollo4p_evb", **options)
    result = export(_quantized(model, inputs), inputs, kernel_provider="ns", target_config=TARGET, helia_aot=opts)
    (saved,) = [p for p in directory.glob("haot_*.pt2") if not p.name.endswith(".debug.pt2")]
    return saved, sorted(blob.module for blob in _blobs(result))


def test_exporting_the_same_model_again_gives_the_same_program_file_and_modules(tmp_path):
    # The saved program leaves out the debug metadata PyTorch writes differently on every export, so its bytes,
    # and with them the digest in the module names and plans, depend only on the quantized program.
    first, first_modules = _export_into(tmp_path / "first", seed=0)
    again, again_modules = _export_into(tmp_path / "again", seed=0)
    assert first.name == again.name and first.read_bytes() == again.read_bytes()
    assert first_modules == again_modules
    other, other_modules = _export_into(tmp_path / "other", seed=1)  # other weights: another model
    assert other.name != first.name and other_modules != first_modules


def test_tracing_marks_do_not_change_the_saved_program(tmp_path):
    # The first export in a process can leave TorchDynamo's _torchdynamo_disable* marks in nodes' `custom`
    # metadata (later ones don't), so one quantized program saved to other bytes, digest and module names.
    from nsx_cortex_m.helia_aot.codegen import save_program

    model, inputs = _seeded_conv(0)
    program = _quantized(model, inputs)
    opts = HeliaAotOptions(output_dir=tmp_path / "plain", platform="apollo4p_evb")
    plain = save_program(program, opts)
    marked = copy.deepcopy(program)
    for node in marked.graph.nodes:
        node.meta.setdefault("custom", {}).update(
            _torchdynamo_disable=True, _torchdynamo_disable_recursive=True, _torchdynamo_disable_method="_ref")
    again = save_program(marked, HeliaAotOptions(output_dir=tmp_path / "marked", platform="apollo4p_evb"))
    assert again.path.name == plain.path.name and again.path.read_bytes() == plain.path.read_bytes()
    # The caller's program keeps its metadata; what the quantizer recorded there stays in the saved program.
    assert all(node.meta["custom"].get("_torchdynamo_disable") for node in marked.graph.nodes)
    kept = [node.meta.get("custom") for node in torch.export.load(again.path).graph.nodes]
    assert any(c and "_arm_annotation_info" in c for c in kept)
    assert not any(c and any(k.startswith("_torchdynamo_disable") for k in c) for c in kept)


def test_a_program_whose_input_is_named_for_a_builtin_saves_and_exports(tmp_path):
    # nn.Sequential names its argument `input`. copy.deepcopy() of a program renames a node named for a Python
    # builtin (`input`, `id`, `filter`) to `input_1` but not its input spec, and torch.export.save() then refuses
    # the copy: the program could not be saved, and a model export with the delegate failed.
    from nsx_cortex_m.helia_aot.codegen import save_program

    model = torch.nn.Sequential(torch.nn.Conv2d(4, 8, 3, padding=1), torch.nn.ReLU())
    inputs = (_cl(1, 4, 6, 6),)
    program = _quantized(model, inputs)
    assert "input" in [node.name for node in program.graph.nodes if node.op == "placeholder"]
    saved = save_program(program, HeliaAotOptions(output_dir=tmp_path / "saved", platform="apollo4p_evb"))
    loaded = torch.export.load(saved.path)
    assert [n.name for n in loaded.graph.nodes] == [n.name for n in program.graph.nodes]
    result = _delegated(program, inputs, tmp_path / "delegated")
    assert [blob.module for blob in _blobs(result)], "the convolution is delegated"


def test_the_debug_program_keeps_the_metadata_the_saved_program_leaves_out(tmp_path):
    saved, _ = _export_into(tmp_path, seed=0, debug_program=True)
    debug = saved.with_suffix(".debug.pt2")
    assert debug.is_file()
    traced = ("from_node", "nn_module_stack", "stack_trace")

    def carrying(path):
        return sum(1 for node in torch.export.load(path).graph.nodes if any(node.meta.get(key) for key in traced))

    assert carrying(saved) == 0 and carrying(debug) > 0
    # Without the option only the reproducible file is written.
    plain, _ = _export_into(tmp_path / "plain", seed=0)
    assert not plain.with_suffix(".debug.pt2").exists() and plain.read_bytes() == saved.read_bytes()


def _dequantize_count(result):
    graph = result.executorch_program.exported_program().graph
    return sum(1 for n in graph.nodes if n.op == "call_function" and "dequantize_per_tensor" in str(n.target))


def test_a_dequantize_shared_outside_the_delegate_exports_and_stays_shared(tmp_path):
    # sigmoid and tanh read one dequantized value and both stay in ExecuTorch. Each consumer gets its own
    # dequantize before partitioning (ExecuTorch refuses a partitioner that changes the graph), and the copies no
    # partition took are merged again, so the program runs as many dequantize kernels as without the delegate.
    model = Fn(lambda m, x: (lambda a: torch.sigmoid(a) + torch.tanh(a))(m["a"](x)), a=torch.nn.Conv2d(4, 8, 1))
    inputs = (_cl(1, 4, 6, 6),)
    quantized = _quantized(model, inputs)
    delegated = _delegated(quantized, inputs, tmp_path)
    plain = export(quantized, inputs, kernel_provider="ns", target_config=TARGET)
    assert len(_blobs(delegated)) == 2  # the convolution, and the add
    assert _dequantize_count(delegated) == _dequantize_count(plain)


def test_the_pte_holds_the_blob_and_none_of_the_build_options(tmp_path):
    # ExecuTorch writes a delegate's compile specs into the PTE; they named the output directory, the platform and
    # the saved program. The runtime reads only the blob, so they are dropped before the program is emitted.
    out_dir = tmp_path / "build_machine_only_path"
    model, inputs = CASES["relu"]
    result = _delegated(_quantized(model, inputs), inputs, out_dir)
    pte = bytes(result.executorch_program.buffer)
    (blob,) = _blobs(result)
    assert blob.module.encode() in pte
    for leaked in (str(out_dir), "build_machine_only_path", "output_dir", "source_path", "apollo4p_evb"):
        assert leaked.encode() not in pte, leaked


def test_arm_provider_rejects_helia_aot(tmp_path):
    model, inputs = CASES["relu"]
    with pytest.raises(ValueError, match="kernel_provider='ns'"):
        export(model.eval(), inputs, kernel_provider="arm", helia_aot=HeliaAotOptions(output_dir=tmp_path))


# -- host bit-exactness ---------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def ns_cmsis_nn_lib(tmp_path_factory):
    root = os.environ.get("NSX_EXECUTORCH_TEST_NS_CMSIS_NN_ROOT")
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not root or not cc:
        pytest.skip("set NSX_EXECUTORCH_TEST_NS_CMSIS_NN_ROOT (ns-cmsis-nn >= 7.47) and provide a host C compiler")
    root = Path(root)
    out = tmp_path_factory.mktemp("ns-cmsis-nn")
    sources = sorted(str(p) for p in (root / "Source").rglob("*.c"))
    flags = ["-O1", "-std=c11", "-w", "-DARM_NN_ENABLE_F32=1", f"-I{root / 'Include'}", f"-I{root / 'Include' / 'Internal'}"]
    subprocess.run([cc, "-c", *flags, *sources], cwd=out, check=True)
    lib = out / "libns_cmsis_nn.a"
    subprocess.run(["ar", "rcs", str(lib), *sorted(str(p) for p in out.glob("*.o"))], check=True)
    return cc, root, lib


def _module_build_args(ns_root, module: Path, name: str) -> list[str]:
    platform_h = (module / "includes-api" / f"{name}_platform.h").read_text()
    placement = sorted(set(re.findall(r"#ifndef\s+(\w+_PUT_\w+)", platform_h)))
    sources = [str(p) for p in sorted((module / "src").glob("*.c")) if not p.name.endswith("_test_case.c")]
    return ["-O1", "-std=c11", "-w", "-DARM_NN_ENABLE_F32=1", *(f"-D{p}=" for p in placement),
            f"-I{module / 'includes-api'}", f"-I{ns_root / 'Include'}", f"-I{ns_root / 'Include' / 'Internal'}",
            *sources]


def _build_host_runner(cc, ns_root, ns_lib, module: Path, name: str, out: Path) -> Path:
    """The delegate's view of a module: found by name through its registration and the runtime registry."""
    exe = out / f"{name}_host"
    subprocess.run([
        cc, *_module_build_args(ns_root, module, name), f"-I{REPO / 'includes-api'}", str(HOST_MAIN),
        str(REPO / "src" / "nsx_helia_aot_registry.c"), str(module / "et" / f"{name}_et_registration.c"),
        str(ns_lib), "-lm", "-o", str(exe),
    ], check=True)
    return exe


def _build_standalone_runner(cc, ns_root, ns_lib, module: Path, name: str, out: Path) -> Path:
    """An application's view of a compile_model() module: <name>_model_init/_run, nothing else."""
    exe = out / f"{name}_standalone"
    subprocess.run([cc, *_module_build_args(ns_root, module, name), f"-DHAOT_NAME={name}", str(STANDALONE_MAIN),
                    str(ns_lib), "-lm", "-o", str(exe)], check=True)
    return exe


def _avg_pool_kernel_oracle(x_q_nchw: torch.Tensor, kernel: int, stride: int, pad: int, pad_value: int) -> torch.Tensor:
    """What ExecuTorch's cortex_m::quantized_avg_pool2d computes on the device: the kernel calls
    arm_avgpool_s8, which sums int8 values (after helia-torch's explicit pad with the zero point) and rounds
    half away from zero. Its Python reference (operators.py) averages dequantized floats and rounds half to
    even instead, so the two differ on exact .5 ties (common for 2x2 windows); the delegate must match the
    kernel."""
    x = torch.nn.functional.pad(x_q_nchw.to(torch.int64), (pad, pad, pad, pad), value=pad_value)
    windows = x.unfold(2, kernel, stride).unfold(3, kernel, stride)
    sums = windows.sum(dim=(-1, -2))
    count = kernel * kernel
    half = count // 2
    rounded = torch.where(sums > 0, (sums + half) // count, -((-(sums - half)) // count))
    return rounded.clamp(-128, 127).to(torch.int8)


# Cases whose ExecuTorch Python reference does not mirror its device kernel: (kernel, stride, pad).
KERNEL_ORACLES = {"avg_pool": (2, 2, 0), "avg_pool_padded": (3, 1, 1)}
# Cases ExecuTorch leaves on the float kernels, which the delegate computes in int8: the dims of the mean.
# nsx-executorch lowers a mean to cortex_m_ns::quantized_mean (arm_mean_s8) only for a contiguous tensor, so
# without the delegate a channels_last one runs aten.mean in float, which the int8 kernel matches to 1 LSB. The
# delegate is held to the int8 operator's reference, as the contiguous "mean" case is.
MEAN_ORACLES = {"mean_channels_last": (2, 3)}


def _mean_kernel_oracle(x_q, dims, in_scale, in_zp, out_scale, out_zp) -> torch.Tensor:
    from nsx_cortex_m.operators_ns import quantized_mean_impl
    from nsx_cortex_m.passes_ns import quantize_multiplier_aot

    count = 1
    for d in dims:
        count *= x_q.shape[d]
    multiplier, shift = quantize_multiplier_aot(in_scale / (out_scale * count))
    mask = [1 if d in dims else 0 for d in range(4)]
    return quantized_mean_impl(x_q, in_zp, mask, True, out_zp, int(multiplier), int(shift))


def _physical_bytes(t: torch.Tensor, order) -> bytes:
    return t.permute(tuple(order)).contiguous().numpy().tobytes()


@dataclass(frozen=True)
class _Boundary:
    """One int8 boundary tensor: (de)quantization and its physical layout."""

    scale: float
    zp: int
    qmin: int
    qmax: int
    order: tuple[int, ...]


def _run_trials(name, inputs, reference, in_bounds, out_bounds, run, tmp_path, trials=4, in_slots=None,
                out_slots=None):
    """Feed `run` quantized random inputs and compare its int8 outputs with the reference kernels'.

    `in_bounds` and `out_bounds` are in the program's order. `in_slots[i]` is the runner's input file that program
    input i goes to and `out_slots[o]` the runner's output file program output o comes from: a delegate's order,
    which need not be the program's (by default they are the same)."""
    in_slots = list(range(len(in_bounds))) if in_slots is None else in_slots
    out_slots = list(range(len(out_bounds))) if out_slots is None else out_slots
    gen = torch.Generator().manual_seed(1234)
    for trial in range(trials):
        xs = [(torch.randn(x.shape, generator=gen) * (1 + trial)).to(
            memory_format=torch.channels_last if x.dim() == 4 and x.is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format) for x in inputs]
        in_paths, x_qs = [None] * len(xs), []
        for x, b, slot in zip(xs, in_bounds, in_slots):
            x_q = torch.ops.cortex_m.quantize_per_tensor(x, b.scale, b.zp, b.qmin, b.qmax, torch.int8)
            x_qs.append(x_q)
            in_paths[slot] = tmp_path / f"in{slot}.bin"
            in_paths[slot].write_bytes(_physical_bytes(x_q, b.order))
        ys = reference.edge_module(*xs)
        ys = ys if isinstance(ys, (tuple, list)) else (ys,)
        expected = [None] * len(out_bounds)
        for y, b, slot in zip(ys, out_bounds, out_slots):
            if name in KERNEL_ORACLES:
                kernel, stride, pad = KERNEL_ORACLES[name]
                assert (in_bounds[0].scale, in_bounds[0].zp) == (b.scale, b.zp), "pooling shares its input quantization"
                y_q = _avg_pool_kernel_oracle(x_qs[0], kernel, stride, pad, in_bounds[0].zp)
            elif name in MEAN_ORACLES:
                x_b = in_bounds[0]
                y_q = _mean_kernel_oracle(x_qs[0], MEAN_ORACLES[name], x_b.scale, x_b.zp, b.scale, b.zp)
                float_q = torch.clamp(torch.round(y / b.scale) + b.zp, b.qmin, b.qmax)
                assert (y_q.to(torch.int64) - float_q.to(torch.int64)).abs().max() <= 1
            else:
                y_q = torch.clamp(torch.round(y / b.scale) + b.zp, b.qmin, b.qmax).to(torch.int8)
                assert torch.equal((y_q.float() - b.zp) * b.scale, y), "reference output is not on its int8 grid"
            expected[slot] = _physical_bytes(y_q, b.order)
        out_paths = [tmp_path / f"out{o}.bin" for o in range(len(expected))]
        run(in_paths, [(p, len(e)) for p, e in zip(out_paths, expected)])
        for o, (path, exp) in enumerate(zip(out_paths, expected)):
            got = path.read_bytes()
            diffs = sum(a != b for a, b in zip(got, exp))
            assert got == exp, f"{name} trial {trial} output {o}: {diffs}/{len(exp)} bytes differ"


def _runner_args(in_paths, out_specs) -> list[str]:
    return [str(len(in_paths)), *map(str, in_paths), str(len(out_specs)), *(f"{p}:{n}" for p, n in out_specs)]


@pytest.mark.parametrize("name", list(CASES))
def test_bit_exact_on_host(name, tmp_path, ns_cmsis_nn_lib):
    cc, ns_root, ns_lib = ns_cmsis_nn_lib
    model, inputs = CASES[name]
    quantized = _quantized(model, inputs)
    delegated = _delegated(quantized, inputs, tmp_path / "modules")
    reference = export(quantized, inputs, kernel_provider="ns", target_config=TARGET)

    (blob,) = _blobs(delegated)  # fully delegated: one partition
    ops = build_manifest(delegated, delegated.executorch_program.buffer, "ns")["operators"]
    assert set(ops["cortex_m"]) <= {"cortex_m::quantize_per_tensor.out", "cortex_m::dequantize_per_tensor.out"}
    assert not ops["cortex_m_ns"] and not ops["portable"], ops
    program_q, dq_nodes = _boundaries(delegated)
    # In the delegate's order, as the module's buffers are; the program's own order is kept to pair its inputs and
    # outputs with the reference's.
    q_nodes, delegate_dq = _delegate_order(program_q, dq_nodes)
    # The blob's tensor contract is what the firmware checks the module against (the host runner below does not
    # read it): one int8 entry per tensor crossing the delegate boundary, in argument order, of that tensor's size.
    assert blob.inputs == tuple(TensorContract(SCALAR_TYPES["int8"], q.meta["val"].numel()) for q in q_nodes)
    assert blob.outputs == tuple(
        TensorContract(SCALAR_TYPES["int8"], dq.args[0].meta["val"].numel()) for dq in delegate_dq)
    # In the program's order, to pair with the reference's inputs and outputs.
    in_bounds = [_Boundary(*map(float, q.args[1:2]), *map(int, q.args[2:5]), dim_order(q.meta["val"]))
                 for q in program_q]
    out_bounds = [_Boundary(*map(float, dq.args[1:2]), *map(int, dq.args[2:5]), dim_order(dq.args[0].meta["val"]))
                  for dq in dq_nodes]
    exe = _build_host_runner(cc, ns_root, ns_lib, tmp_path / "modules" / blob.module, blob.module, tmp_path)

    def run(in_paths, out_specs):
        subprocess.run([str(exe), blob.module, *_runner_args(in_paths, out_specs)], check=True)

    # The module's buffers, and the runner's files, are in the delegate's order.
    _run_trials(name, inputs, reference, in_bounds, out_bounds, run, tmp_path,
                in_slots=[q_nodes.index(q) for q in program_q], out_slots=[delegate_dq.index(dq) for dq in dq_nodes])


# -- compile_model: the whole model in heliaAOT, no ExecuTorch runtime ------------------------------------------


def test_compile_model_writes_a_plain_module(tmp_path):
    model, inputs = CASES["kws_ds_cnn"]
    # The quantized program as a user would hand it over: saved and loaded as a .pt2.
    torch.export.save(_quantized(model, inputs), tmp_path / "kws.pt2")
    compiled = compile_model(torch.export.load(tmp_path / "kws.pt2"), None, _host_options(tmp_path / "out"),
                             name="kws")
    module = tmp_path / "out" / "kws"
    assert compiled.module_dir == module and (module / "nsx-module.yaml").is_file()
    assert (module / "includes-api" / "kws_model.h").is_file()
    # No ExecuTorch registration: a plain heliaAOT module.
    assert not (module / "et").exists() and "nsx_helia_aot" not in (module / "CMakeLists.txt").read_text()
    (x,) = compiled.inputs
    (y,) = compiled.outputs
    assert (x.shape, x.dim_order, x.physical_shape, x.dtype) == ((1, 1, 49, 10), (0, 2, 3, 1), (1, 49, 10, 1), "int8")
    assert (y.shape, y.physical_shape, y.nbytes) == ((1, 12), (1, 12), 12)
    manifest = json.loads((module / "kws_io.json").read_text())
    assert manifest["module"] == "kws" and manifest["inputs"][0]["scale"] == x.scale


def test_io_tensor_quantize_rounds_as_the_helium_boundary_kernel(tmp_path):
    model, inputs = CASES["conv3x3_relu"]
    compiled = compile_model(_quantized(model, inputs), None, _host_options(tmp_path))
    (x_spec,) = compiled.inputs
    # Away from a rounding tie, it agrees with the host's reference kernel.
    x = inputs[0] * 3
    kernel = torch.ops.cortex_m.quantize_per_tensor(x, x_spec.scale, x_spec.zero_point, x_spec.qmin, x_spec.qmax,
                                                    torch.int8)
    assert torch.equal(x_spec.quantize(x), kernel.permute(x_spec.dim_order).contiguous())
    # At one, it rounds as the Cortex-M55 kernel does (backends/cortex_m/ops/op_quantize_per_tensor.cpp). 0.35 is
    # 0.3499999940395355 in float32; times 10, the reciprocal of float32(0.1), it is 3.4999999403953552. The vector
    # loop rounds that exact product, to 3. The scalar loop, for the last numel % 16 elements, rounds it to float32
    # first, 3.5, and then to the even 4. The host's reference kernel gives 4 everywhere.
    spec = IoTensor(name="x", shape=(1, 17), dim_order=(0, 1), physical_shape=(1, 17), dtype="int8",
                    scale=float(torch.tensor(0.1, dtype=torch.float32)), zero_point=0, qmin=-128, qmax=127)
    assert spec.quantize(torch.full((1, 17), 0.35)).tolist() == [[3] * 16 + [4]]
    assert torch.ops.cortex_m.quantize_per_tensor(torch.full((1, 17), 0.35), spec.scale, 0, -128, 127,
                                                  torch.int8).tolist() == [[4] * 17]
    # Out of range saturates.
    assert spec.quantize(torch.tensor([[-1e4] * 16 + [1e4]])).tolist() == [[-128] * 16 + [127]]
    # dequantize() reads the module's bytes (physical layout) as the boundary kernel reads the logical tensor.
    (y_spec,) = compiled.outputs
    q = torch.randint(-128, 128, y_spec.physical_shape, dtype=torch.int8)
    logical = q.permute([y_spec.dim_order.index(d) for d in range(len(y_spec.dim_order))])
    kernel = torch.ops.cortex_m.dequantize_per_tensor(logical, y_spec.scale, y_spec.zero_point, y_spec.qmin,
                                                      y_spec.qmax, torch.int8)
    assert y_spec.dequantize(q).shape == kernel.shape and torch.equal(y_spec.dequantize(q), kernel)


def test_compile_model_refuses_a_partially_supported_model(tmp_path):
    model, inputs = _conv_sigmoid_conv()
    with pytest.raises(NotFullyDelegableError) as info:
        compile_model(_quantized(model, inputs), None, _host_options(tmp_path))
    assert "aten.sigmoid has no AIR mapping" in info.value.rejected.get("aten_sigmoid_default", "")
    assert "export(..., helia_aot=" in str(info.value)
    assert not any(tmp_path.iterdir()), "nothing is generated for a refused model"


def test_compile_model_names_the_module_by_the_saved_program(tmp_path):
    # The whole program is partition 0 of the saved .pt2; heliaAOT's plan names the model by that file.
    import hashlib
    import json

    model, inputs = CASES["relu"]
    compiled = compile_model(_quantized(model, inputs), None, _host_options(tmp_path))
    (saved,) = tmp_path.glob("haot_*.pt2")
    digest = hashlib.sha256(saved.read_bytes()).hexdigest()
    assert compiled.name == f"haot_{digest[:10]}_0"
    plan = json.loads((compiled.module_dir / f"{compiled.name}_plan.json").read_text())
    assert plan["model"] == {"file": saved.name, "sha256": digest, "subgraph": 0}
    # Compiling the same quantized model again names the same module: the saved program is reproducible.
    again = compile_model(_quantized(model, inputs), None, _host_options(tmp_path / "again"))
    assert again.name == compiled.name


def test_compile_model_rejects_a_bad_name(tmp_path):
    model, inputs = CASES["relu"]
    with pytest.raises(ValueError, match="C identifier"):
        compile_model(model.eval(), inputs, _host_options(tmp_path), name="kws-v1")


@pytest.mark.parametrize("name", list(CASES))
def test_compile_model_bit_exact_on_host(name, tmp_path, ns_cmsis_nn_lib):
    """The standalone module computes what the non-delegated ExecuTorch program does, byte for byte -- and so,
    with test_bit_exact_on_host, what the delegate does."""
    cc, ns_root, ns_lib = ns_cmsis_nn_lib
    model, inputs = CASES[name]
    quantized = _quantized(model, inputs)
    reference = export(quantized, inputs, kernel_provider="ns", target_config=TARGET)
    module_name = f"m_{name}"
    compiled = compile_model(quantized, None, _host_options(tmp_path / "modules"), name=module_name)
    exe = _build_standalone_runner(cc, ns_root, ns_lib, compiled.module_dir, module_name, tmp_path)
    in_bounds = [_Boundary(t.scale, t.zero_point, t.qmin, t.qmax, t.dim_order) for t in compiled.inputs]
    out_bounds = [_Boundary(t.scale, t.zero_point, t.qmin, t.qmax, t.dim_order) for t in compiled.outputs]

    def run(in_paths, out_specs):
        subprocess.run([str(exe), *_runner_args(in_paths, out_specs)], check=True)

    _run_trials(name, inputs, reference, in_bounds, out_bounds, run, tmp_path)


# -- compile_model(test_inputs=...): heliaAOT's test case, with golden data made here ---------------------------

_TEST_CASE_MAIN = """\
#include "{name}_test_case.h"
int main(void) {{ return {name}_test_case_init() != 0 ? 2 : ({name}_test_case_run() != 0 ? 1 : 0); }}
"""


def _run_test_case(cc, ns_root, ns_lib, module: Path, name: str, out: Path) -> int:
    """Build the module with its generated test case and run it: 0 when every output is within tolerance."""
    main_c = out / f"{name}_test_main.c"
    main_c.write_text(_TEST_CASE_MAIN.format(name=name))
    exe = out / f"{name}_test_case"
    subprocess.run([cc, *_module_build_args(ns_root, module, name), str(module / "src" / f"{name}_test_case.c"),
                    str(main_c), str(ns_lib), "-lm", "-o", str(exe)], check=True)
    return subprocess.run([str(exe)], stdout=subprocess.DEVNULL).returncode


def test_golden_data_is_the_int8_boundary_of_one_sample(tmp_path):
    import numpy as np

    model, inputs = CASES["kws_ds_cnn"]
    compiled = compile_model(_quantized(model, inputs), None, _host_options(tmp_path), name="kws",
                             test_inputs=inputs)
    assert compiled.golden_data == tmp_path / "kws_golden.npz"
    with np.load(compiled.golden_data) as golden:
        assert sorted(golden.files) == ["input_0", "output_0"]
        (x,), (y,) = compiled.inputs, compiled.outputs
        assert golden["input_0"].dtype == golden["output_0"].dtype == np.int8
        assert golden["input_0"].shape == x.physical_shape and golden["output_0"].shape == y.physical_shape
        assert np.array_equal(golden["input_0"], x.quantize(inputs[0]).numpy())
    assert (compiled.module_dir / "src" / "kws_test_case.c").is_file()
    # Without test inputs there is no test case and no golden data.
    plain = compile_model(_quantized(model, inputs), None, _host_options(tmp_path / "plain"), name="kws")
    assert plain.golden_data is None and not (plain.module_dir / "src" / "kws_test_case.c").exists()


def test_a_rejected_rebuild_keeps_the_last_good_golden_data(tmp_path):
    import numpy as np

    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    first = compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=inputs)
    with np.load(first.golden_data) as golden:
        kept = {key: golden[key].copy() for key in golden.files}
    test_case = (first.module_dir / "src" / "m_test_case.c").read_text()
    # Another stimulus, and a test setting heliaAOT refuses (a negative tolerance) before it writes the module.
    other = tuple(-x for x in inputs)
    options = _host_options(tmp_path)
    options.extra = {"test": {"tolerance": -1}}
    with pytest.raises(Exception, match="tolerance"):
        compile_model(quantized, None, options, name="m", test_inputs=other)
    with np.load(first.golden_data) as golden:
        assert sorted(golden.files) == sorted(kept)
        assert all(np.array_equal(golden[key], kept[key]) for key in kept), "the golden data still matches"
    assert (first.module_dir / "src" / "m_test_case.c").read_text() == test_case
    assert not list(tmp_path.glob(".m_golden.*")), "no staged copy is left"


@pytest.mark.skipif(os.name == "nt", reason="probes the lock with fcntl")
def test_a_module_build_holds_its_lock_while_it_publishes_and_rolls_back_golden_data(tmp_path, monkeypatch):
    # Two builds of one module share <name>_golden.npz. Each holds the module's lock from writing its golden data
    # until it has either kept it or put the last good file back, so neither reads or rolls back the other's.
    import fcntl

    from nsx_cortex_m.helia_aot import standalone

    def locked():
        with open(tmp_path / ".m.lock", "a+b") as other:  # another open file: flock does not share with it
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(other, fcntl.LOCK_UN)
            return False

    golden, held = tmp_path / "m_golden.npz", []
    real_replace = os.replace

    def replacing(src, dst, *args, **kwargs):
        if Path(dst) == golden:
            held.append(("publish" if Path(src).name == "new.npz" else "roll back", locked()))
        return real_replace(src, dst, *args, **kwargs)

    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=inputs)  # the last good build
    monkeypatch.setattr(os, "replace", replacing)

    def rejected(*args, **kwargs):
        raise RuntimeError("heliaAOT rejects this build")

    monkeypatch.setattr(standalone, "generate_module", rejected)
    with pytest.raises(RuntimeError, match="rejects"):
        compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=inputs)
    assert held == [("publish", True), ("roll back", True)]
    assert not locked()


def test_helia_aot_reads_the_golden_data_under_its_final_name(tmp_path, monkeypatch):
    # heliaAOT's HTML report and the configuration it saves name test.golden_data: a staged, deleted path would
    # make that configuration unusable and the report differ between identical rebuilds.
    import numpy as np

    from nsx_cortex_m.helia_aot import standalone

    seen = []
    real = standalone.generate_module

    def recording(air, options, name, source, **kwargs):
        seen.append(Path(options.extra["test"]["golden_data"]))
        return real(air, options, name, source, **kwargs)

    monkeypatch.setattr(standalone, "generate_module", recording)
    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    for _ in range(2):  # a first build, then a rebuild over it
        compiled = compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=inputs)
    assert seen == [compiled.golden_data, compiled.golden_data] == [tmp_path / "m_golden.npz"] * 2
    with np.load(compiled.golden_data) as golden:
        assert sorted(golden.files) == ["input_0", "output_0"]
    # No staging file or directory is left; .m.lock is the module's lock (codegen._module_lock), which stays.
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith((".", "m_golden")) and p.name != ".m.lock"]
    assert leftovers == ["m_golden.npz"]


def test_the_last_good_golden_data_stays_in_place_until_the_new_one_is_complete(tmp_path, monkeypatch):
    # A process killed mid-rebuild (no chance to restore) must leave a complete golden file under the final name,
    # never none or a half-written one: the old one is kept as a hard link and the new one moved in atomically.
    import numpy as np

    from nsx_cortex_m.helia_aot import standalone

    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    first = compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=inputs)
    golden = first.golden_data
    with np.load(golden) as data:
        old = {key: data[key].copy() for key in data.files}
    old_inode = golden.stat().st_ino
    checked = []
    real_savez, real_generate = np.savez, standalone.generate_module

    def savez(path, **arrays):
        with np.load(golden) as data:  # still the last good file, complete, while the new one is written
            assert all(np.array_equal(data[key], old[key]) for key in old)
        checked.append("write")
        return real_savez(path, **arrays)

    def generate(air, options, name, source, **kwargs):
        backups = [p for p in tmp_path.glob(".m_golden.*/*") if p.stat().st_ino == old_inode]
        assert backups, "the last good file is kept as itself, not a copy"
        with np.load(golden) as data:
            assert not all(np.array_equal(data[key], old[key]) for key in old), "heliaAOT reads the new data"
        checked.append("generate")
        return real_generate(air, options, name, source, **kwargs)

    monkeypatch.setattr(np, "savez", savez)
    monkeypatch.setattr(standalone, "generate_module", generate)
    compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=tuple(-x for x in inputs))
    assert checked == ["write", "generate"]
    assert not list(tmp_path.glob(".m_golden.*")), "no backup is left"


def test_a_backup_that_fails_leaves_the_last_good_golden_data_alone(tmp_path, monkeypatch):
    # On a file system without hard links the backup is a copy, which can fail partway (a full disk): the half-written
    # copy must not be put back over the intact golden file.
    import shutil

    import numpy as np

    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    first = compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=inputs)
    before = first.golden_data.read_bytes()

    def no_link(src, dst):
        raise OSError("no hard links here")

    def partial_copy(src, dst, **kwargs):
        Path(dst).write_bytes(Path(src).read_bytes()[:10])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "link", no_link)
    monkeypatch.setattr(shutil, "copy2", partial_copy)
    with pytest.raises(OSError, match="No space left"):
        compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=tuple(-x for x in inputs))
    assert first.golden_data.read_bytes() == before
    with np.load(first.golden_data) as golden:
        assert sorted(golden.files) == ["input_0", "output_0"]
    assert not list(tmp_path.glob(".m_golden.*")), "no staging directory is left"


def test_a_manifest_that_fails_after_the_module_is_written_leaves_the_module_and_its_golden_data_together(
    tmp_path, monkeypatch
):
    # Once heliaAOT has written the module, its test case is this build's: putting the last good golden data back
    # then would pair the new module with the old data, and the last build's manifest would describe the old one.
    import numpy as np

    from nsx_cortex_m.helia_aot import standalone

    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    other = tuple(-x for x in inputs)
    first = compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=inputs)
    manifest = first.module_dir / "m_io.json"
    assert manifest.is_file()
    expected = compile_model(quantized, None, _host_options(tmp_path / "expected"), name="m", test_inputs=other)

    def full_disk(self, path=None):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(standalone.CompiledModel, "write_manifest", full_disk)
    with pytest.raises(OSError, match="No space left"):
        compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=other)
    test_case = Path("src") / "m_test_case.c"
    assert (first.module_dir / test_case).read_text() == (expected.module_dir / test_case).read_text()
    with np.load(first.golden_data) as golden, np.load(expected.golden_data) as want:
        assert sorted(golden.files) == sorted(want.files)
        assert all(np.array_equal(golden[key], want[key]) for key in want.files), "the golden data is the module's"
    assert not manifest.exists(), "no manifest describes another build's module"
    assert not list(tmp_path.glob(".m_golden.*")), "no staging directory is left"


@pytest.mark.parametrize("failure", ["heliaaot_copy", "after_heliaaot"])
def test_a_build_that_fails_while_or_after_heliaaot_writes_the_module_keeps_the_last_good_one_whole(
    tmp_path, monkeypatch, failure
):
    # heliaAOT 1.14 exports a module directory by removing the old one and copying the new one in, so a failure
    # in that copy, or in anything after heliaAOT returns, must not reach the module directory: otherwise the
    # golden data put back would sit beside another (or half a) module.
    import numpy as np
    from helia_aot import converter as helia_converter

    from nsx_cortex_m.helia_aot import codegen

    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    first = compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=inputs)
    files = {p.relative_to(first.module_dir): p.read_bytes() for p in first.module_dir.rglob("*") if p.is_file()}
    with np.load(first.golden_data) as golden:
        golden_before = {key: golden[key].copy() for key in golden.files}

    if failure == "heliaaot_copy":
        real_copy = helia_converter._copy_module_directory

        def half_copied(source, destination):
            real_copy(source, destination)
            next(p for p in Path(destination).rglob("*.c")).unlink()
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(helia_converter, "_copy_module_directory", half_copied)
    else:
        real_convert = codegen.convert_air

        def converted_then_failed(air_model, cfg):
            real_convert(air_model, cfg)
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(codegen, "convert_air", converted_then_failed)
    with pytest.raises(Exception, match="No space left|space"):
        compile_model(quantized, None, _host_options(tmp_path), name="m", test_inputs=tuple(-x for x in inputs))
    after = {p.relative_to(first.module_dir): p.read_bytes() for p in first.module_dir.rglob("*") if p.is_file()}
    assert after == files, "the last good module, its manifest included, is unchanged"
    with np.load(first.golden_data) as golden:
        assert sorted(golden.files) == sorted(golden_before)
        assert all(np.array_equal(golden[key], golden_before[key]) for key in golden.files)
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".m") and p.name != ".m.lock") == [], (
        "no staging directory is left"
    )


@pytest.mark.parametrize("name", ["previous", "m"])
def test_a_module_builds_again_whatever_its_name(tmp_path, name):
    # The staging directory holds the new module under its own name and the last one under another: no module
    # name may be the second.
    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    first = compile_model(quantized, None, _host_options(tmp_path), name=name)
    again = compile_model(quantized, None, _host_options(tmp_path), name=name)
    assert again.module_dir == first.module_dir and (again.module_dir / "CMakeLists.txt").is_file()
    assert not list(tmp_path.glob(f".{name}.module.*")), "no staging directory is left"


def test_a_module_that_cannot_be_moved_in_puts_the_last_one_back(tmp_path, monkeypatch):
    model, inputs = CASES["conv3x3_relu"]
    quantized = _quantized(model, inputs)
    first = compile_model(quantized, None, _host_options(tmp_path), name="m")
    files = {p.relative_to(first.module_dir): p.read_bytes() for p in first.module_dir.rglob("*") if p.is_file()}
    real_replace = os.replace

    def refused(src, dst, *args, **kwargs):
        if Path(dst) == first.module_dir and Path(src).parent.name == "new":
            raise OSError(13, "Permission denied")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(OSError, match="Permission denied"):
        compile_model(quantized, None, _host_options(tmp_path), name="m")
    after = {p.relative_to(first.module_dir): p.read_bytes() for p in first.module_dir.rglob("*") if p.is_file()}
    assert after == files
    assert not list(tmp_path.glob(".m.module.*")), "no staging directory is left"


def test_a_manifest_write_that_fails_leaves_the_last_manifest_whole(tmp_path, monkeypatch):
    model, inputs = CASES["conv3x3_relu"]
    compiled = compile_model(_quantized(model, inputs), None, _host_options(tmp_path), name="m")
    manifest = compiled.module_dir / "m_io.json"
    before = manifest.read_bytes()
    real_replace = os.replace

    def full_disk(src, dst, *args, **kwargs):
        if Path(dst) == manifest:
            raise OSError(28, "No space left on device")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", full_disk)
    with pytest.raises(OSError, match="No space left"):
        compiled.write_manifest()
    assert manifest.read_bytes() == before
    assert [p.name for p in compiled.module_dir.iterdir() if p.name.startswith(".m_io")] == [], "no temporary file"


def test_the_golden_data_and_manifest_files_follow_the_umask(tmp_path):
    model, inputs = CASES["conv3x3_relu"]
    old = os.umask(0o022)
    try:
        compiled = compile_model(_quantized(model, inputs), None, _host_options(tmp_path), name="m",
                                 test_inputs=inputs)
    finally:
        os.umask(old)
    assert compiled.golden_data.stat().st_mode & 0o777 == 0o644
    assert (compiled.module_dir / "m_io.json").stat().st_mode & 0o777 == 0o644, "and so does the manifest"


# The last two are the operators whose reference kernels round a step differently from the device's.
@pytest.mark.parametrize("name", ["kws_ds_cnn", "mul", "layer_scale", "avg_pool", "mean_channels_last"])
def test_the_generated_test_case_passes_on_host(name, tmp_path, ns_cmsis_nn_lib):
    cc, ns_root, ns_lib = ns_cmsis_nn_lib
    model, inputs = CASES[name]
    module_name = f"m_{name}"
    compiled = compile_model(_quantized(model, inputs), None, _host_options(tmp_path / "modules"),
                             name=module_name, test_inputs=inputs)
    assert _run_test_case(cc, ns_root, ns_lib, compiled.module_dir, module_name, tmp_path) == 0


class _DictOutputs(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 1)

    def forward(self, x):
        y = self.conv(x)
        return {"conv": y, "nested": (torch.relu(y), torch.nn.functional.hardtanh(y, -1.0, 1.0))}


def test_a_model_with_structured_outputs_gets_its_test_case(tmp_path, ns_cmsis_nn_lib):
    cc, ns_root, ns_lib = ns_cmsis_nn_lib
    import numpy as np

    torch.manual_seed(0)
    inputs = (torch.randn(1, 4, 4, 4).to(memory_format=torch.channels_last),)
    compiled = compile_model(_quantized(_DictOutputs().eval(), inputs), None, _host_options(tmp_path / "modules"),
                             name="structured", test_inputs=inputs)
    with np.load(compiled.golden_data) as golden:
        assert sorted(golden.files) == ["input_0", "output_0", "output_1", "output_2"]
    assert _run_test_case(cc, ns_root, ns_lib, compiled.module_dir, "structured", tmp_path) == 0


class _PairInput(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 1)

    def forward(self, pair):
        a, b = pair
        return torch.relu(self.conv(a) + b)


def test_a_model_with_structured_inputs_gets_its_test_case(tmp_path, ns_cmsis_nn_lib):
    cc, ns_root, ns_lib = ns_cmsis_nn_lib
    import numpy as np

    torch.manual_seed(0)
    a, b = (torch.randn(1, 4, 4, 4).to(memory_format=torch.channels_last) for _ in range(2))
    calibration = [((torch.randn_like(a), torch.randn_like(b)),) for _ in range(8)]
    quantized = quantize(_PairInput().eval(), ((a, b),), kernel_provider="ns", calibration_samples=calibration)
    # One test input per module input: the leaves of the model's inputs.
    compiled = compile_model(quantized, None, _host_options(tmp_path / "modules"), name="pair", test_inputs=[a, b])
    with np.load(compiled.golden_data) as golden:
        assert sorted(golden.files) == ["input_0", "input_1", "output_0"]
    assert _run_test_case(cc, ns_root, ns_lib, compiled.module_dir, "pair", tmp_path) == 0


def test_the_generated_test_case_fails_on_wrong_expected_outputs(tmp_path, ns_cmsis_nn_lib, monkeypatch):
    from nsx_cortex_m.helia_aot import standalone

    cc, ns_root, ns_lib = ns_cmsis_nn_lib
    model, inputs = CASES["conv3x3_relu"]
    real = standalone.golden_arrays

    def off_by_three(*args):
        arrays = real(*args)
        arrays["output_0"] = arrays["output_0"] + (arrays["output_0"] < 100) * 3  # stays in int8
        return {key: value.astype("int8") for key, value in arrays.items()}

    monkeypatch.setattr(standalone, "golden_arrays", off_by_three)
    compiled = compile_model(_quantized(model, inputs), None, _host_options(tmp_path / "modules"), name="wrong",
                             test_inputs=inputs)
    assert _run_test_case(cc, ns_root, ns_lib, compiled.module_dir, "wrong", tmp_path) != 0


def test_golden_outputs_are_computed_from_the_stored_input_codes(tmp_path, ns_cmsis_nn_lib):
    # Inputs whose code differs between the target's rounding (IoTensor.quantize) and the host's: the expected
    # outputs must come from the codes stored in the golden data, so the test case passes with no tolerance.
    import numpy as np

    cc, ns_root, ns_lib = ns_cmsis_nn_lib
    model, inputs = CASES["relu"]
    quantized = _quantized(model, inputs)
    (spec,) = compile_model(quantized, None, _host_options(tmp_path / "probe")).inputs
    inverse = np.float32(1) / np.float32(spec.scale)
    # float32 values within a few ulps of each half-way point, kept where the two roundings disagree.
    ties = (np.arange(-60.5, 60.5, 1.0) / np.float64(inverse)).astype(np.float32)
    ulp = np.spacing(ties)
    near = np.concatenate([ties + k * ulp for k in range(-4, 5)]).astype(np.float32)
    splits = list(near[np.rint(near.astype(np.float64) * np.float64(inverse)) != np.rint(near * inverse)])
    assert len(splits) >= 4, "no inputs that round differently at this scale"
    physical = torch.zeros(spec.physical_shape)
    flat = physical.reshape(-1)
    flat[:16] = torch.tensor((splits * 16)[:16])  # the vector loop's elements
    x = physical.permute([spec.dim_order.index(d) for d in range(len(spec.dim_order))])
    host = torch.ops.cortex_m.quantize_per_tensor(x, spec.scale, spec.zero_point, spec.qmin, spec.qmax, torch.int8)
    assert not torch.equal(spec.quantize(x), host.permute(spec.dim_order).contiguous()), "the roundings agree"

    options = _host_options(tmp_path / "modules")
    options.extra = {"test": {"tolerance": 0}}
    compiled = compile_model(quantized, None, options, name="ties", test_inputs=(x,))
    assert _run_test_case(cc, ns_root, ns_lib, compiled.module_dir, "ties", tmp_path) == 0


def test_a_test_setting_in_extra_is_kept(tmp_path):
    model, inputs = CASES["conv1x1"]
    options = _host_options(tmp_path)
    options.extra = {"test": {"tolerance": 0}}
    compiled = compile_model(_quantized(model, inputs), None, options, name="exact", test_inputs=inputs)
    test_case = (compiled.module_dir / "src" / "exact_test_case.c").read_text()
    assert "if (diff > (int)0.0)" in test_case and "if (diff > (int)1.0)" not in test_case
    assert options.extra == {"test": {"tolerance": 0}}, "the caller's options are left alone"


def test_test_inputs_that_do_not_fit_the_model_are_refused(tmp_path):
    model, inputs = CASES["conv1x1"]
    quantized = _quantized(model, inputs)
    with pytest.raises(ValueError, match=r"has 1 input\(s\), but 2 test input\(s\)"):
        compile_model(quantized, None, _host_options(tmp_path), test_inputs=(*inputs, *inputs))
    with pytest.raises(ValueError, match="test input 0 has shape"):
        compile_model(quantized, None, _host_options(tmp_path), test_inputs=(torch.randn(1, 16, 4, 4),))
