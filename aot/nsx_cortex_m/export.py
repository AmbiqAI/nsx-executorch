# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# Export entry point for nsx-executorch models.
#
# kernel_provider="arm" reproduces the stock Cortex-M flow exactly (stock
# quantizer, stock pass list, stock to_edge config) — graphs are unchanged
# from upstream behavior and contain no cortex_m_ns:: ops.
#
# kernel_provider="ns" additionally lowers sub, hardswish, mean, standalone
# relu/relu6/hardtanh/clamp and leaky_relu to cortex_m_ns:: kernels backed by
# ns-cmsis-nn. The resulting PTE requires a runtime built with
# NSX_EXECUTORCH_CMSIS_NN_PROVIDER=ns and NSX_EXECUTORCH_ENABLE_NS_OPS=ON;
# it fails fast at Method load on provider=arm builds.

import functools
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch
from executorch.backends.cortex_m.passes.cortex_m_pass_manager import (
    CortexMPassManager,
)
from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
from executorch.backends.cortex_m.target_config import CortexMTargetConfig
from executorch.exir import EdgeCompileConfig, to_edge
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from .pass_manager_ns import NsCortexMPassManager
from .quantizer_ns import NsCortexMQuantizer

if TYPE_CHECKING:
    from .helia_aot import HeliaAotOptions


class MissingKernelError(ValueError):
    """The lowered program calls an operator that no kernel the firmware can register implements."""


class KernelCatalogWarning(UserWarning):
    """No portable kernel catalog was found, so export() could not check the program's operators."""


class RelaxedMathWarning(UserWarning):
    """A float program runs on the portable kernels, which firmware builds with relaxed math by default."""


def _pinned_catalog() -> Path:
    """functions.yaml of the ExecuTorch the firmware builds (the external/executorch submodule), when this package
    runs from an nsx-executorch checkout."""
    return Path(__file__).resolve().parents[2] / "external" / "executorch" / "kernels" / "portable" / "functions.yaml"


def _catalog_text() -> "str | None":
    """The portable kernel catalog: the firmware's pinned one when its source tree is here, else the installed
    ExecuTorch's; None when there is neither."""
    pinned = _pinned_catalog()
    if pinned.is_file():
        return pinned.read_text()
    from importlib.resources import files

    try:
        return (files("executorch") / "kernels" / "portable" / "functions.yaml").read_text()
    except (FileNotFoundError, ModuleNotFoundError):
        return None


@functools.lru_cache(maxsize=1)
def _portable_kernels() -> "frozenset[str] | None":
    """The operators ExecuTorch's portable kernel library implements, from its functions.yaml (see _catalog_text);
    None when no catalog is found."""
    text = _catalog_text()
    if text is None:
        return None
    aten = {f"aten::{name}" for name in re.findall(r"^- op: (\S+)$", text, flags=re.MULTILINE)}
    # Others are listed by schema, with their namespace, or without one for an aten operator
    # (bitwise_left_shift.Tensor_out).
    schemas = {
        f"{namespace or 'aten'}::{name}"
        for namespace, name in re.findall(r"^- func: (?:(\w+)::)?([\w.]+)\(", text, flags=re.MULTILINE)
    }
    return frozenset(aten | schemas)


def _portable_operators(executorch_program) -> list[str]:
    """The operators of the serialized program that are not cortex_m::/cortex_m_ns:: kernels or prim ops: the ones
    the firmware must register from the portable kernels."""
    from .manifest import classify_operator

    plan = executorch_program._emitter_output.program.execution_plan[0]
    names = {op.name + (f".{op.overload}" if op.overload else "") for op in plan.operators}
    return sorted(name for name in names if classify_operator(name) == "portable")


class GccOnlyKernelWarning(UserWarning):
    """The program calls portable kernels that only an arm-none-eabi-gcc firmware build provides."""


def _warn_gcc_only(portable_ops: Sequence[str]) -> None:
    from .manifest import GCC_ONLY_PORTABLE_OPS

    needed = sorted(set(portable_ops) & GCC_ONLY_PORTABLE_OPS)
    if needed:
        warnings.warn(
            f"the program calls {', '.join(needed)}, whose portable kernels need std::random_device: build the "
            "firmware with arm-none-eabi-gcc. An ATfE build has no std::random_device on bare metal and refuses "
            "them in NSX_EXECUTORCH_PORTABLE_SELECT_OPS_LIST.",
            GccOnlyKernelWarning,
            stacklevel=3,
        )


def _check_kernels(executorch_program) -> None:
    """Refuse a program that calls an operator with no kernel: the firmware could not register it, and the PTE
    would fail at configure (an unknown select-ops entry) or at Method load. cortex_m:: and cortex_m_ns::
    operators are the CMSIS-NN kernels'; everything else must be a portable kernel or a prim op."""
    portable = _portable_kernels()
    if portable is None:
        warnings.warn(
            "no portable kernel catalog (kernels/portable/functions.yaml) was found in external/executorch or the "
            "installed ExecuTorch, so the program's operators were not checked against the kernels the firmware "
            "has: an operator with no kernel would fail at firmware configure or at Method load instead.",
            KernelCatalogWarning,
            stacklevel=3,
        )
        return
    missing = [name for name in _portable_operators(executorch_program) if name not in portable]
    if missing:
        raise MissingKernelError(
            f"the program calls {', '.join(missing)}, which no ExecuTorch kernel implements, so the firmware "
            "could not run it. The Cortex-M passes lower an int8 hardsigmoid only right after a convolution, "
            "linear or max pool, and the arm provider lowers hardswish the same way; anywhere else it stays a "
            "float operator. Move the activation after such a layer, or lower the model unquantized "
            "(quantize_model=False / --no-quantize), which decomposes it into operators that have kernels."
        )


@dataclass
class ExportResult:
    executorch_program: Any
    edge_ops: dict[str, int]
    # Every operator the program calls that runs on ExecuTorch's portable kernels: the
    # ATen operators no Cortex-M pass lowered (an NS qualifier declined them, or the
    # program is float). Prim ops, which the runtime registers itself, are left out.
    portable_fallback_ops: list[str] = field(default_factory=list)
    # Edge-stage graph module (functional cortex_m/cortex_m_ns ops with
    # Python reference impls); usable for host-side numeric checks. The
    # serialized program uses .out variants which have no host kernels.
    edge_module: Any = None
    # Provider this program was lowered for; recorded in the sidecar.
    kernel_provider: str = "arm"
    # Method I/O quantization parameters when exported with int8_io=True:
    # {"inputs": {idx: (scale, zp, qmin, qmax, dtype)}, "outputs": {...}}.
    # Empty when the method keeps the float32 boundary.
    io_qparams: dict = field(default_factory=dict)
    # False for a float program lowered unquantized (quantize_model=False): it computes in its own dtype on the
    # portable kernels, which need NSX_EXECUTORCH_PORTABLE_RELAXED_MATH=OFF (the sidecar's requires_strict_float).
    quantized: bool = True

    @property
    def portable_select_ops_list(self) -> str:
        """Value for the NSX_EXECUTORCH_PORTABLE_SELECT_OPS_LIST cache option:
        every portable operator this program calls (the sidecar's list)."""
        return ",".join(sorted(self.portable_fallback_ops))

    def write_pte(self, path, sidecar: bool = True) -> None:
        """Serialize the program; by default also write the `<path>.json`
        sidecar manifest that target builds use to self-configure."""
        with open(path, "wb") as f:
            f.write(self.executorch_program.buffer)
        if sidecar:
            from .manifest import write_sidecar

            write_sidecar(self, path, self.kernel_provider)


def _stock_edge_compile_config() -> EdgeCompileConfig:
    # Must match backends/cortex_m/test/tester.py CortexMToEdge exactly.
    return EdgeCompileConfig(
        preserve_ops=[
            torch.ops.aten.linear.default,
            torch.ops.aten.hardsigmoid.default,
            torch.ops.aten.hardsigmoid_.default,
            torch.ops.aten.hardswish.default,
            torch.ops.aten.hardswish_.default,
        ],
        _check_ir_validity=False,
        _core_aten_ops_exception_list=[torch.ops.aten.max_pool2d.default],
    )


def _count_edge_ops(exported_program) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in exported_program.graph_module.graph.nodes:
        if node.op != "call_function":
            continue
        name = getattr(node.target, "_name", None) or str(node.target)
        counts[name] = counts.get(name, 0) + 1
    return counts


def is_pt2e_quantized(exported_program: torch.export.ExportedProgram) -> bool:
    """True when the graph already carries PT2E quantize/dequantize ops."""
    for node in exported_program.graph_module.graph.nodes:
        if node.op != "call_function":
            continue
        name = getattr(node.target, "_name", None) or str(node.target)
        if "quantized_decomposed" in name or "torchao.quant" in name:
            return True
    return False


def _check_kernel_provider(kernel_provider: str) -> None:
    if kernel_provider not in ("arm", "ns"):
        raise ValueError(
            f"kernel_provider must be 'arm' or 'ns', got {kernel_provider!r}"
        )


def _as_exported_program(
    model: "torch.nn.Module | torch.export.ExportedProgram",
    example_inputs: tuple[Any, ...],
) -> torch.export.ExportedProgram:
    if isinstance(model, torch.export.ExportedProgram):
        return model
    try:
        model = model.eval()
    except NotImplementedError:
        # torch.export.ExportedProgram.module() graph modules refuse eval();
        # they are already in inference form.
        pass
    return torch.export.export(model, example_inputs, strict=True)


def quantize(
    model: "torch.nn.Module | torch.export.ExportedProgram",
    example_inputs: tuple[Any, ...],
    kernel_provider: str = "arm",
    calibration_samples: Optional[Sequence[tuple[Any, ...]]] = None,
) -> torch.export.ExportedProgram:
    """PT2E-quantize a float model with the provider's quantizer.

    This is THE quantization step for the nsx-executorch flow — the CLI,
    export(), and fixture tooling all funnel through it. `model` may be an
    eager module or a float ExportedProgram; an already-quantized program is
    rejected (there is nothing left to do — pass it to export() instead).
    Calibration falls back to `example_inputs` when no samples are given.
    Returns the quantized ExportedProgram (int8 weights/activations,
    quantize/dequantize at the float method boundary) — the artifact to
    hand to torch.export.save() or export().
    """
    _check_kernel_provider(kernel_provider)
    quantizer = NsCortexMQuantizer() if kernel_provider == "ns" else CortexMQuantizer()

    exported = _as_exported_program(model, example_inputs)
    if is_pt2e_quantized(exported):
        raise ValueError(
            "the model is already PT2E-quantized; there is nothing to "
            "quantize — pass it directly to export()"
        )

    prepared = prepare_pt2e(exported.module(), quantizer)
    if calibration_samples is not None:
        for sample in calibration_samples:
            prepared(*sample)
    else:
        prepared(*example_inputs)
    converted = convert_pt2e(prepared)
    return torch.export.export(converted, example_inputs, strict=True)


def export(
    model: "torch.nn.Module | torch.export.ExportedProgram",
    example_inputs: tuple[Any, ...],
    kernel_provider: str = "arm",
    calibration_samples: Optional[Sequence[tuple[Any, ...]]] = None,
    target_config: Optional[CortexMTargetConfig] = None,
    int8_io: bool = False,
    helia_aot: Optional["HeliaAotOptions"] = None,
    quantize_model: bool = True,
) -> ExportResult:
    """Quantize (if needed), lower and serialize `model` for the provider.

    `model` may be an eager module or a `torch.export.ExportedProgram` (e.g.
    a loaded .pt2). A float program is PT2E-quantized via quantize() with
    the provider's quantizer; a program that already carries PT2E
    quantize/dequantize ops skips quantization and goes straight to kernel
    lowering, so its baked-in quantization recipe decides what the pass
    managers can match. `calibration_samples` is only meaningful when
    quantization happens here and is rejected otherwise.

    With `int8_io=True` the serialized method takes and returns the int8
    tensors directly (like an int8 TFLite model): the boundary
    quantize/dequantize ops are removed via ExecuTorch's QuantizeInputs/
    QuantizeOutputs passes and their scales/zero-points are reported in
    `ExportResult.io_qparams` — the caller is then responsible for
    quantizing inputs and dequantizing outputs on the host side. The
    default keeps the float32 method boundary.

    With `helia_aot=HeliaAotOptions(output_dir=...)` (kernel_provider="ns"),
    the subgraphs heliaAOT can compile are delegated to HeliaAotBackend: each
    becomes a heliaAOT NSX module in output_dir, and the PTE calls it through
    the delegate. Everything else lowers as usual. The quantized program is
    saved to output_dir as `<module_prefix>_<digest>.pt2`; each partition's
    heliaAOT plan names it by that file and the partition's index. See
    helia_aot/.

    With `quantize_model=False` a float program is not quantized: it lowers
    in its own floating-point dtype (float32, or float16 / bfloat16 if the
    model was cast before torch.export) and every operator runs on
    ExecuTorch's portable kernels. An already-quantized program lowers as
    usual. `calibration_samples`, `int8_io` and `helia_aot` need an int8
    program and are rejected for a float one.

    Returns an ExportResult with the ExecutorchProgramManager, the edge op
    histogram and the portable operators the program calls (with the
    matching select-ops list value).
    """
    _check_kernel_provider(kernel_provider)

    exported = _as_exported_program(model, example_inputs)
    if not quantize_model and not is_pt2e_quantized(exported):
        refused = [
            name
            for name, given in (
                ("calibration_samples", calibration_samples is not None),
                ("int8_io", int8_io),
                ("helia_aot", helia_aot is not None),
            )
            if given
        ]
        if refused:
            raise ValueError(
                f"{', '.join(refused)}: only for an int8 program, and with "
                "quantize_model=False this float model stays unquantized"
            )
        return _lower_float(exported, kernel_provider)
    if is_pt2e_quantized(exported):
        if calibration_samples is not None:
            raise ValueError(
                "calibration_samples were given, but the model is already "
                "PT2E-quantized; calibration only applies when this export "
                "performs the quantization"
            )
        final_export = exported
    else:
        final_export = quantize(
            exported,
            example_inputs,
            kernel_provider=kernel_provider,
            calibration_samples=calibration_samples,
        )
    edge_manager = to_edge(final_export, compile_config=_stock_edge_compile_config())
    return _lower_edge(final_export, edge_manager, kernel_provider, target_config, int8_io, helia_aot)


def _lower_float(exported, kernel_provider) -> ExportResult:
    """export() for a float program that stays unquantized.

    The stock edge config keeps linear, hardswish and hardsigmoid whole for the int8 kernels; ExecuTorch has
    no portable kernel for them, so a float program takes the default config, which decomposes every operator
    into the core ATen operators the portable kernels implement. The Cortex-M passes, which lower int8
    operators to the CMSIS-NN kernels, do not run.
    """
    edge_manager = to_edge(exported, compile_config=EdgeCompileConfig())
    edge_ops = _count_edge_ops(edge_manager.exported_program())
    # check_guards=False: otherwise PyTorch adds a guard call_module unless a file on the call stack has
    # `executorch` or `torchao` in its path, so the result would depend on where the package is installed.
    edge_module = edge_manager.exported_program().module(check_guards=False)
    executorch_program = edge_manager.to_executorch()
    _check_kernels(executorch_program)
    portable_ops = _portable_operators(executorch_program)
    _warn_gcc_only(portable_ops)
    warnings.warn(
        "the program is not quantized, so every operator runs on the portable kernels in the model's own dtype. "
        "Build its firmware with NSX_EXECUTORCH_PORTABLE_RELAXED_MATH=OFF: the default relaxed math assumes "
        "finite values, and NaN, infinities or log(0) would give wrong results.",
        RelaxedMathWarning,
        stacklevel=3,
    )
    return ExportResult(
        executorch_program=executorch_program,
        edge_ops=edge_ops,
        portable_fallback_ops=portable_ops,
        edge_module=edge_module,
        kernel_provider=kernel_provider,
        quantized=False,
    )


def _lower_edge(final_export, edge_manager, kernel_provider, target_config, int8_io, helia_aot) -> ExportResult:
    """export() from the edge program on: `final_export` is the quantized program and `edge_manager` its
    to_edge() result, which this lowers in place. helia_aot.build() calls it with the edge program it has
    already imported, so a model is lowered to the edge dialect once."""
    pass_manager_cls = NsCortexMPassManager if kernel_provider == "ns" else CortexMPassManager
    io_qparams: dict = {}
    if int8_io:
        # Must run while the boundary ops are still quantized_decomposed
        # (the Cortex-M pass manager below rewrites them to cortex_m::).
        # edge_program_manager=None keeps the qparams out of the PTE's
        # config methods; they are reported via ExportResult instead.
        from executorch.exir.passes.quantize_io_pass import (
            QuantizeInputs,
            QuantizeOutputs,
        )

        io_program = edge_manager.exported_program()
        quantize_inputs = QuantizeInputs(
            None,
            list(range(len(io_program.graph_signature.user_inputs))),
            exported_program=io_program,
        )
        quantize_outputs = QuantizeOutputs(
            None,
            list(range(len(io_program.graph_signature.user_outputs))),
            exported_program=io_program,
        )
        quantize_inputs.call(io_program.graph_module)
        quantize_outputs.call(io_program.graph_module)
        # The passes rewrite the graph but not its signature, whose boundary
        # names are now stale. The NS pass manager rebuilds the program anyway;
        # to_backend() verifies it first, so rebuild it here for both paths.
        from executorch.exir.program._program import (
            _update_exported_program_graph_module,
        )

        edge_manager._edge_programs["forward"] = _update_exported_program_graph_module(
            io_program, io_program.graph_module
        )
        io_qparams = {
            "inputs": quantize_inputs.quant_args,
            "outputs": quantize_outputs.dequant_args,
        }

    if helia_aot is None:
        pass_manager = pass_manager_cls(
            edge_manager.exported_program(), target_config=target_config
        )
        edge_manager._edge_programs["forward"] = pass_manager.transform()
    else:
        if kernel_provider != "ns":
            raise ValueError("helia_aot needs kernel_provider='ns' (heliaAOT links ns-cmsis-nn)")
        from .helia_aot.codegen import save_program

        source = save_program(final_export, helia_aot)
        edge_manager = _lower_with_helia_aot(edge_manager, helia_aot, target_config, source)

    edge_ops = _count_edge_ops(edge_manager.exported_program())
    edge_module = edge_manager.exported_program().module()

    executorch_program = edge_manager.to_executorch()
    _check_kernels(executorch_program)
    portable_ops = _portable_operators(executorch_program)
    _warn_gcc_only(portable_ops)
    return ExportResult(
        executorch_program=executorch_program,
        edge_ops=edge_ops,
        portable_fallback_ops=portable_ops,
        edge_module=edge_module,
        kernel_provider=kernel_provider,
        io_qparams=io_qparams,
    )


def _lower_with_helia_aot(edge_manager, options, target_config, source):
    """Delegate the int8 subgraphs heliaAOT converts, then lower the rest with the NS passes.

    The partitioner and HeliaAotBackend read the quantized edge program before the NS passes, through
    heliaAOT's PT2E front end; every delegate takes and returns int8 tensors. ``source`` is the saved quantized
    program: each partition's heliaAOT plan names it by that file and the partition's index.
    """
    from executorch.exir.lowered_backend_module import LoweredBackendModule

    from .helia_aot import BACKEND_ID, HeliaAotPartitioner
    from .helia_aot.partitioner import duplicate_dequantizes, merge_dequantizes

    # Before partitioning, not in the partitioner: ExecuTorch refuses a partitioner that changes the graph.
    duplicate_dequantizes(edge_manager.exported_program().graph_module)
    edge_manager = edge_manager.to_backend(
        HeliaAotPartitioner(options, source, edge_manager.exported_program())
    )
    # Consumers that all stayed in ExecuTorch share one dequantize again.
    merge_dequantizes(edge_manager.exported_program().graph_module)
    edge_manager._edge_programs["forward"] = NsCortexMPassManager(
        edge_manager.exported_program(), target_config=target_config
    ).transform()
    # The compile specs told HeliaAotBackend.preprocess() where and what to generate. ExecuTorch would write them
    # into the PTE (output_dir, platform, the program file's name and digest); the runtime reads only the blob.
    for module in edge_manager.exported_program().graph_module.modules():
        if isinstance(module, LoweredBackendModule) and module.backend_id == BACKEND_ID:
            module._compile_specs = []
    return edge_manager
