# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# The CLI must take the same export() path as the Python API for both
# supported .pt2 flavors: a float32 program is quantized here (--calibrate),
# an already-INT8 program is lowered as-is and rejects --calibrate.

import importlib
import re

import pytest
import torch
from ns_tester import ramp_tensor

from nsx_cortex_m import quantize
from nsx_cortex_m.cli import main
from nsx_cortex_m.manifest import load_sidecar


class ConvReluModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 4, kernel_size=3, padding=1)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x))


def _example():
    return (ramp_tensor(-2, 2, (1, 2, 8, 8)),)


@pytest.fixture()
def float_pt2(tmp_path):
    torch.manual_seed(0)
    exported = torch.export.export(ConvReluModel().eval(), _example(), strict=True)
    path = tmp_path / "model_float.pt2"
    torch.export.save(exported, path)
    return path


@pytest.fixture()
def int8_pt2(tmp_path):
    torch.manual_seed(0)
    quantized = quantize(ConvReluModel().eval(), _example(), kernel_provider="arm")
    path = tmp_path / "model_int8.pt2"
    torch.export.save(quantized, path)
    return path


def _compile(pt2_path, out_path, *extra):
    return main(["compile", str(pt2_path), "-o", str(out_path), *extra])


def test_compile_float_pt2_quantizes_and_lowers(float_pt2, tmp_path):
    out = tmp_path / "float.pte"
    assert _compile(float_pt2, out, "--provider", "arm") == 0
    manifest = load_sidecar(out)
    assert any("cortex_m" in op for op in manifest["operators"]["cortex_m"])


def test_compile_int8_pt2_lowers_without_calibration(int8_pt2, tmp_path):
    out = tmp_path / "int8.pte"
    assert _compile(int8_pt2, out, "--provider", "arm") == 0
    manifest = load_sidecar(out)
    assert any("cortex_m" in op for op in manifest["operators"]["cortex_m"])


def test_compile_int8_and_float_pt2_lower_identically(float_pt2, int8_pt2, tmp_path):
    float_out = tmp_path / "from_float.pte"
    int8_out = tmp_path / "from_int8.pte"
    # Calibrate the float path with the example input, matching what
    # quantize() used for the int8 fixture, so the recipes coincide.
    assert _compile(float_pt2, float_out, "--provider", "arm", "--calibrate", "random:1") == 0
    assert _compile(int8_pt2, int8_out, "--provider", "arm") == 0
    float_ops = load_sidecar(float_out)["operators"]["cortex_m"]
    int8_ops = load_sidecar(int8_out)["operators"]["cortex_m"]
    assert float_ops == int8_ops


def test_compile_int8_pt2_rejects_calibrate_flag(int8_pt2, tmp_path):
    with pytest.raises(SystemExit, match="already PT2E-quantized"):
        _compile(int8_pt2, tmp_path / "x.pte", "--calibrate", "random:4")


def test_compile_int8_io_flag_serializes_int8_boundary(int8_pt2, tmp_path):
    out = tmp_path / "int8_io.pte"
    assert _compile(int8_pt2, out, "--provider", "arm", "--int8-io") == 0
    manifest = load_sidecar(out)
    assert manifest["inputs"][0]["dtype"] == "CHAR"  # ExecuTorch ScalarType name for int8
    assert manifest["outputs"][0]["dtype"] == "CHAR"


def test_export_int8_io_reports_qparams(int8_pt2):
    import torch as _torch

    from nsx_cortex_m import export

    exported = _torch.export.load(str(int8_pt2))
    result = export(exported, _example(), kernel_provider="arm", int8_io=True)
    (in_scale, in_zp, *_rest) = result.io_qparams["inputs"][0]
    assert in_scale > 0
    assert result.io_qparams["outputs"][0][4] == _torch.int8


def test_compile_float_pt2_with_int8_io_quantizes_then_strips_boundary(float_pt2, tmp_path):
    """The quantize-here-then-strip flow: a float .pt2 with --int8-io must be
    PT2E-quantized inside export() and still serialize an int8 boundary."""
    out = tmp_path / "float_int8_io.pte"
    assert _compile(float_pt2, out, "--provider", "arm", "--int8-io") == 0
    manifest = load_sidecar(out)
    assert manifest["inputs"][0]["dtype"] == "CHAR"  # ExecuTorch ScalarType name for int8
    assert manifest["outputs"][0]["dtype"] == "CHAR"
    assert any("cortex_m" in op for op in manifest["operators"]["cortex_m"])


def test_export_int8_io_from_eager_float_model_reports_qparams():
    import torch as _torch

    from nsx_cortex_m import export

    _torch.manual_seed(0)
    result = export(
        ConvReluModel().eval(), _example(), kernel_provider="arm", int8_io=True
    )
    assert result.io_qparams["inputs"][0][0] > 0  # scale
    assert result.io_qparams["outputs"][0][4] == _torch.int8


def test_compile_rejects_non_tensor_positional_inputs(tmp_path):
    import torch as _torch

    class ScaledAdd(_torch.nn.Module):
        def forward(self, x, factor: int):
            return x + factor

    exported = _torch.export.export(
        ScaledAdd().eval(), (ramp_tensor(-2, 2, (4, 8)), 3), strict=True
    )
    path = tmp_path / "non_tensor.pt2"
    _torch.export.save(exported, path)
    with pytest.raises(SystemExit, match="non-tensor inputs"):
        _compile(path, tmp_path / "x.pte")


# --no-quantize: a float model lowers in its own dtype on ExecuTorch's portable kernels.


class FloatModel(torch.nn.Module):
    """Linear and hardswish, which the int8 edge config keeps whole and which have no portable kernel."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 4, kernel_size=3, padding=1)
        self.linear = torch.nn.Linear(4 * 8 * 8, 10)

    def forward(self, x):
        return torch.softmax(self.linear(torch.nn.functional.hardswish(self.conv(x)).flatten(1)), dim=-1)


def _portable_kernels() -> frozenset[str]:
    """The operators ExecuTorch's portable kernel library implements, as export() reads them."""
    from nsx_cortex_m.export import _portable_kernels as portable_kernels

    kernels = portable_kernels()
    assert kernels is not None, "the installed ExecuTorch ships kernels/portable/functions.yaml"
    return kernels


def _float_pt2(tmp_path, dtype):
    torch.manual_seed(0)
    model = FloatModel().eval().to(dtype)
    example = (ramp_tensor(-2, 2, (1, 2, 8, 8)).to(dtype),)
    path = tmp_path / f"model_{str(dtype).split('.')[-1]}.pt2"
    torch.export.save(torch.export.export(model, example, strict=True), path)
    return path, model, example


def test_export_no_quantize_edge_module_has_no_guard_call(monkeypatch):
    # ExportedProgram.module() adds a guard call_module unless a file on the call stack has `executorch` or
    # `torchao` in its path, as every file of a checkout under such a folder does. Allow it here, as an install
    # elsewhere would: the float path's edge_module must not depend on where the package is installed.
    import torch.export._unlift as unlift

    from nsx_cortex_m import export

    monkeypatch.setattr(unlift, "_ok_to_generate_guards_fn", lambda: True)
    torch.manual_seed(0)
    result = export(FloatModel().eval(), (ramp_tensor(-2, 2, (1, 2, 8, 8)),), quantize_model=False)
    assert [n.target for n in result.edge_module.graph.nodes if n.op == "call_module"] == []


@pytest.mark.parametrize(
    ("dtype", "scalar_type", "tolerance"),
    [(torch.float32, "FLOAT", 1e-6), (torch.float16, "HALF", 1e-2), (torch.bfloat16, "BFLOAT16", 5e-2)],
)
def test_compile_no_quantize_lowers_a_float_model_on_portable_kernels(tmp_path, dtype, scalar_type, tolerance):
    from executorch.extension.pybindings.portable_lib import _load_for_executorch_from_buffer

    path, model, example = _float_pt2(tmp_path, dtype)
    out = tmp_path / "float.pte"
    assert _compile(path, out, "--no-quantize") == 0

    manifest = load_sidecar(out)
    assert manifest["operators"]["cortex_m"] == manifest["operators"]["cortex_m_ns"] == []
    assert manifest["helia_aot_modules"] == []
    assert [tensor["dtype"] for tensor in manifest["inputs"] + manifest["outputs"]] == [scalar_type] * 2
    # Every operator must have a portable kernel, or the firmware cannot run the PTE.
    assert set(manifest["operators"]["portable"]) <= _portable_kernels()

    # The runtime reads the program from these bytes without copying them, so they must outlive the module.
    program = out.read_bytes()
    module = _load_for_executorch_from_buffer(program)
    (output,) = module.forward(list(example))
    assert output.dtype == dtype
    torch.testing.assert_close(output.float(), model(*example).float(), atol=tolerance, rtol=0)


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (("--calibrate", "random:2"), "--calibrate"),
        (("--int8-io",), "--int8-io"),
        (("--helia-aot", "module"), "--helia-aot module"),
        (("--helia-aot", "delegate"), "--helia-aot delegate"),
        (("--test-case",), "--test-case"),
        (("--name", "kws"), "--name"),
        (("--platform", "apollo510_evb"), "--platform"),
        (("--helia-aot-dir", "modules"), "--helia-aot-dir"),
        (("--debug-program",), "--debug-program"),
    ],
)
def test_compile_no_quantize_refuses_what_needs_an_int8_model(float_pt2, tmp_path, flags, named):
    with pytest.raises(SystemExit, match=f"{named} needs an int8 model"):
        _compile(float_pt2, tmp_path / "x.pte", "--no-quantize", *flags)


def test_compile_no_quantize_lowers_an_int8_model_as_usual(int8_pt2, tmp_path):
    out = tmp_path / "int8.pte"
    assert _compile(int8_pt2, out, "--provider", "arm", "--no-quantize") == 0
    assert load_sidecar(out)["operators"]["cortex_m"]


def test_export_without_quantization_refuses_int8_options():
    from nsx_cortex_m import export

    with pytest.raises(ValueError, match="int8_io: only for an int8 program"):
        export(ConvReluModel().eval(), _example(), kernel_provider="ns", quantize_model=False, int8_io=True)


# A program that calls an operator no kernel implements is refused at export, not left to fail on the target.


class HardSigmoid(torch.nn.Module):
    """A standalone hardsigmoid: the Cortex-M passes lower it only after a convolution, linear or max pool."""

    def forward(self, x):
        return torch.nn.functional.hardsigmoid(x)


@pytest.mark.parametrize("provider", ["arm", "ns"])
def test_export_refuses_an_operator_no_kernel_implements(provider):
    from nsx_cortex_m import MissingKernelError, export

    with pytest.raises(MissingKernelError, match=r"aten::hardsigmoid\.out"):
        export(HardSigmoid().eval(), _example(), kernel_provider=provider)


def test_compile_names_the_operator_no_kernel_implements(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "hardsigmoid.pt2"
    torch.export.save(torch.export.export(HardSigmoid().eval(), _example(), strict=True), path)
    with pytest.raises(SystemExit, match=r"aten::hardsigmoid\.out"):
        _compile(path, tmp_path / "x.pte", "--helia-aot", "off")
    assert not (tmp_path / "x.pte").exists()


def test_the_same_model_unquantized_has_kernels_for_every_operator(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "hardsigmoid.pt2"
    torch.export.save(torch.export.export(HardSigmoid().eval(), _example(), strict=True), path)
    out = tmp_path / "float.pte"
    assert _compile(path, out, "--no-quantize") == 0
    assert set(load_sidecar(out)["operators"]["portable"]) <= _portable_kernels()


def test_portable_kernels_listed_without_a_namespace_are_aten():
    # functions.yaml lists some aten operators by schema with no namespace (bitwise_left_shift.Tensor_out).
    kernels = _portable_kernels()
    assert "aten::bitwise_left_shift.Tensor_out" in kernels
    assert "dim_order_ops::_to_dim_order_copy.out" in kernels


class AddFloat(torch.nn.Module):
    def forward(self, x, y):
        return x + y


def test_the_select_list_names_every_portable_operator_the_program_calls(tmp_path):
    from nsx_cortex_m import export

    example = (ramp_tensor(-2, 2, (1, 8)), ramp_tensor(-1, 1, (1, 8)))
    result = export(AddFloat().eval(), example, kernel_provider="ns", quantize_model=False)
    assert "aten::add.out" in result.portable_fallback_ops
    result.write_pte(tmp_path / "add.pte")
    # The same list the sidecar records, which configures the firmware.
    assert result.portable_select_ops_list == load_sidecar(tmp_path / "add.pte")["portable_select_ops_list"]


def test_prim_ops_are_left_out_of_both_select_lists():
    # The runtime registers prim ops itself; counting them in the select list would count them twice against
    # MAX_KERNEL_NUM. Views lower to view_copy here, so the prim ops are added to a lowered program's table.
    from executorch.exir.schema import Operator

    from nsx_cortex_m import export
    from nsx_cortex_m.export import _portable_operators
    from nsx_cortex_m.manifest import build_manifest

    example = (ramp_tensor(-2, 2, (1, 8)), ramp_tensor(-1, 1, (1, 8)))
    result = export(AddFloat().eval(), example, kernel_provider="ns", quantize_model=False)
    plan = result.executorch_program._emitter_output.program.execution_plan[0]
    plan.operators += [Operator(name="executorch_prim::et_view", overload="default"),
                       Operator(name="aten::sym_size", overload="int")]
    manifest = build_manifest(result, result.executorch_program.buffer, "ns")
    assert manifest["operators"]["portable"] == ["aten::add.out"]
    portable = _portable_operators(result.executorch_program)
    assert portable == ["aten::add.out"]
    assert manifest["portable_select_ops_list"] == ",".join(portable)


class _Noise(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x):
        if self.kind == "rand":
            return x + torch.rand(x.shape)
        if self.kind == "randn":
            return x + torch.randn(x.shape)
        return torch.nn.functional.dropout(x, 0.5, training=True)


@pytest.mark.parametrize("kind, operator", [("rand", "aten::rand.out"), ("randn", "aten::randn.out"),
                                            ("dropout", "aten::native_dropout.out")])
def test_a_random_operator_is_kept_for_gcc_and_named_as_gcc_only(kind, operator, tmp_path):
    # Their portable kernels need std::random_device, which ATfE's bare-metal libc++ lacks: an ATfE firmware build
    # refuses them, a GCC build registers them. The export keeps them and says so.
    from nsx_cortex_m import export
    from nsx_cortex_m.export import GccOnlyKernelWarning
    from nsx_cortex_m.manifest import build_manifest, lowering_report

    with pytest.warns(GccOnlyKernelWarning, match=re.escape(operator) + ".*arm-none-eabi-gcc"):
        result = export(_Noise(kind), (ramp_tensor(-1, 1, (1, 8)),), quantize_model=False)
    assert operator in result.portable_fallback_ops
    manifest = build_manifest(result, result.executorch_program.buffer, "ns")
    assert operator in manifest["portable_select_ops_list"].split(",")
    assert "arm-none-eabi-gcc" in lowering_report(manifest)


def test_a_program_without_random_operators_has_no_gcc_note(recwarn):
    from nsx_cortex_m import export
    from nsx_cortex_m.export import GccOnlyKernelWarning
    from nsx_cortex_m.manifest import build_manifest, lowering_report

    example = (ramp_tensor(-2, 2, (1, 8)), ramp_tensor(-1, 1, (1, 8)))
    result = export(AddFloat().eval(), example, quantize_model=False)
    assert not [w for w in recwarn if issubclass(w.category, GccOnlyKernelWarning)]
    manifest = build_manifest(result, result.executorch_program.buffer, "ns")
    assert "arm-none-eabi-gcc" not in lowering_report(manifest)


def test_the_gcc_only_operators_are_the_ones_the_atfe_build_refuses():
    # The ATfE build's guard (CMakeLists.txt) and the export's list must name the same operators.
    from pathlib import Path

    from nsx_cortex_m.manifest import GCC_ONLY_PORTABLE_OPS

    cmake = (Path(__file__).resolve().parents[2] / "CMakeLists.txt").read_text()
    guard = re.search(r'NSX_EXECUTORCH_PORTABLE_SELECT_OPS_LIST MATCHES\s+"aten::\(([a-z_|]+)\)', cmake)
    assert guard, "the ATfE guard on the portable select list moved"
    assert {f"aten::{name}.out" for name in guard.group(1).split("|")} == GCC_ONLY_PORTABLE_OPS


def test_a_float_program_is_marked_for_strict_float_kernels(tmp_path):
    # Firmware builds the portable kernels with relaxed math by default, which assumes finite values: a float
    # program says so in a warning and in its sidecar, so a build configured from sidecars can act on it.
    from nsx_cortex_m import export, RelaxedMathWarning
    from nsx_cortex_m.manifest import build_manifest

    example = (ramp_tensor(-2, 2, (1, 8)), ramp_tensor(-1, 1, (1, 8)))
    with pytest.warns(RelaxedMathWarning, match="NSX_EXECUTORCH_PORTABLE_RELAXED_MATH=OFF"):
        result = export(AddFloat().eval(), example, quantize_model=False)
    assert result.quantized is False
    assert build_manifest(result, result.executorch_program.buffer, "ns")["requires_strict_float"] is True


def test_an_int8_program_is_not_marked_for_strict_float_kernels(int8_pt2, tmp_path, recwarn):
    from nsx_cortex_m import RelaxedMathWarning

    out = tmp_path / "int8.pte"
    assert main(["compile", str(int8_pt2), "-o", str(out)]) == 0
    assert load_sidecar(out)["requires_strict_float"] is False
    assert not [w for w in recwarn if issubclass(w.category, RelaxedMathWarning)]


def test_compile_no_quantize_gives_the_relaxed_math_advice_once(float_pt2, tmp_path, capsys, recwarn):
    from nsx_cortex_m import RelaxedMathWarning

    out = tmp_path / "float.pte"
    assert main(["compile", str(float_pt2), "-o", str(out), "--no-quantize"]) == 0
    assert capsys.readouterr().err.count("NSX_EXECUTORCH_PORTABLE_RELAXED_MATH=OFF") == 1
    assert not [w for w in recwarn if issubclass(w.category, RelaxedMathWarning)]
    assert load_sidecar(out)["requires_strict_float"] is True


def test_the_kernel_check_reads_the_firmwares_pinned_catalog_first(tmp_path, monkeypatch):
    # The firmware builds external/executorch: its catalog, when the source tree is here, decides what has a kernel.
    from nsx_cortex_m import export, MissingKernelError
    export_module = importlib.import_module("nsx_cortex_m.export")  # the package's export is the function

    pinned = tmp_path / "functions.yaml"
    pinned.write_text("- op: mul.out\n")  # no add.out
    monkeypatch.setattr(export_module, "_pinned_catalog", lambda: pinned)
    example = (ramp_tensor(-2, 2, (1, 8)), ramp_tensor(-1, 1, (1, 8)))
    export_module._portable_kernels.cache_clear()  # the catalog is read once per process
    try:
        with pytest.raises(MissingKernelError, match=r"aten::add\.out"):
            export(AddFloat().eval(), example, quantize_model=False)
    finally:
        export_module._portable_kernels.cache_clear()


def test_the_kernel_check_warns_when_it_has_no_catalog(tmp_path, monkeypatch):
    from nsx_cortex_m import export, KernelCatalogWarning
    export_module = importlib.import_module("nsx_cortex_m.export")  # the package's export is the function

    monkeypatch.setattr(export_module, "_catalog_text", lambda: None)
    example = (ramp_tensor(-2, 2, (1, 8)), ramp_tensor(-1, 1, (1, 8)))
    export_module._portable_kernels.cache_clear()  # the catalog is read once per process
    try:
        with pytest.warns(KernelCatalogWarning, match="were not checked"):
            export(AddFloat().eval(), example, quantize_model=False)
    finally:
        export_module._portable_kernels.cache_clear()
