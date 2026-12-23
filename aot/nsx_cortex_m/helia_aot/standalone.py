# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# Compile a whole PyTorch model with heliaAOT, without ExecuTorch.
#
# When heliaAOT covers every operator, the delegated PTE is just
# quantize -> HeliaAotBackend -> dequantize, and the ExecuTorch runtime only
# loads the program and calls the generated code. compile_model() produces that
# generated code on its own: one plain heliaAOT NSX module that the
# application calls directly (<name>_model_init / <name>_model_run), with no
# PTE, ExecuTorch runtime or delegate registry. The module computes exactly
# what the delegate computes (same PT2E front end, same AIR, same heliaAOT rules).
#
# The method boundary becomes the application's job: inputs are passed in as
# int8 and outputs come back as int8, in the tensors' physical (dim order)
# layout; CompiledModel.inputs/outputs give the scales, zero points and
# layouts to (de)quantize with.
#
# With test_inputs, the module also carries heliaAOT's test case: the inputs and
# the outputs the model's reference kernels compute for them (golden_arrays),
# which the generated <name>_test_case code runs and checks on the target.
#
# A model with any operator heliaAOT cannot compile is refused
# (NotFullyDelegableError lists them); export(..., helia_aot=...) handles such
# models, leaving those operators in ExecuTorch.

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from helia_aot.converters.pt2e import BoundaryTensor, import_program
from helia_aot.errors import UnsupportedProgramError

from .codegen import HeliaAotOptions, generate_module, module_lock, module_name_for

MANIFEST_FORMAT = 1


class NotFullyDelegableError(ValueError):
    """heliaAOT cannot compile the whole model; `rejected` maps each node it refuses (an operator, or an input or
    output it cannot take as an int8 tensor) to the reason."""

    def __init__(self, rejected: dict[str, str]):
        self.rejected = dict(rejected)
        lines = "\n".join(f"  {name}: {reason}" for name, reason in self.rejected.items())
        super().__init__(
            f"heliaAOT cannot compile {len(self.rejected)} node(s) of the model, so it needs ExecuTorch "
            f"(export(..., helia_aot=HeliaAotOptions(...)) delegates the rest):\n{lines}"
        )


@dataclass(frozen=True)
class IoTensor:
    """One model input or output at the int8 boundary.

    shape is the logical (PyTorch) shape; physical_shape is the byte layout the generated code uses, i.e.
    shape permuted by dim_order (NHWC for a channels_last 4-D tensor). real = (q - zero_point) * scale.
    """

    name: str
    shape: tuple[int, ...]
    dim_order: tuple[int, ...]
    physical_shape: tuple[int, ...]
    dtype: str
    scale: float
    zero_point: int
    qmin: int
    qmax: int

    @property
    def nbytes(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """`x` (logical shape, float) as the int8 tensor in physical order the module reads.

        Rounded as ExecuTorch's Cortex-M quantize_per_tensor kernel rounds on a Helium target (Cortex-M55), as one call
        on `x` in the module's physical order would. The kernel multiplies by the float32 reciprocal of the scale.
        Its vector loop, over blocks of 16 elements, rounds the exact product to the nearest integer (a fused
        multiply-add); its scalar loop, over the last numel % 16 elements, rounds the product to float32 first.
        The two differ by one code for a few values: 0.35 at a scale of 0.1 is 3 in the vector loop and 4 in the
        scalar one. Values whose code is beyond the int16 range saturate here; the kernel's vector loop narrows
        them to int16 without saturating, so such inputs are out of its range.
        """
        physical = x.to(torch.float32).permute(self.dim_order).contiguous()
        shape = physical.shape
        physical = physical.reshape(-1)
        inverse = torch.tensor(1.0, dtype=torch.float32) / torch.tensor(self.scale, dtype=torch.float32)
        vector = physical.numel() // 16 * 16
        q = torch.cat([
            # A float32 times a float32 is exact in float64, so this rounds the exact product.
            torch.round(physical[:vector].to(torch.float64) * inverse.to(torch.float64)),
            torch.round(physical[vector:] * inverse).to(torch.float64),
        ])
        q = torch.clamp(q + self.zero_point, self.qmin, self.qmax).to(torch.int8)
        return q.reshape(shape)

    def dequantize(self, q: torch.Tensor) -> torch.Tensor:
        """The int8 module output `q` (physical order) as a float tensor in logical order."""
        inverse = [self.dim_order.index(d) for d in range(len(self.dim_order))]
        q = q.reshape(self.physical_shape).permute(inverse)
        return (q.to(torch.float32) - self.zero_point) * self.scale


@dataclass
class AirProgram:
    """A model converted to heliaAOT AIR, with its int8 boundary."""

    air: Any  # helia_aot.air.AirModel
    inputs: list[IoTensor]
    outputs: list[IoTensor]


@dataclass
class CompiledModel:
    name: str
    module_dir: Path
    inputs: list[IoTensor]
    outputs: list[IoTensor]
    air: Any = field(repr=False, default=None)
    golden_data: Optional[Path] = None  # the test case's inputs and expected outputs, when one was asked for

    def manifest(self) -> dict:
        return {
            "format": MANIFEST_FORMAT,
            "module": self.name,
            "inputs": [asdict(t) for t in self.inputs],
            "outputs": [asdict(t) for t in self.outputs],
        }

    def write_manifest(self, path: Optional[Path] = None) -> Path:
        """Write the I/O manifest (default <module_dir>/<name>_io.json) and return its path.

        The manifest is written beside `path` and moved over it, so a write that fails leaves the last one whole."""
        path = Path(path) if path is not None else self.module_dir / f"{self.name}_io.json"
        # A plain open() rather than mkstemp(), so the file follows the umask like the module's other files.
        tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp")
        try:
            with open(tmp, "x") as f:
                f.write(json.dumps(self.manifest(), indent=2) + "\n")
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return path


def _io_tensor(t: BoundaryTensor) -> IoTensor:
    return IoTensor(
        name=t.name,
        shape=t.shape,
        dim_order=t.dim_order,
        physical_shape=t.physical_shape,
        dtype=t.dtype,
        scale=t.scale,
        zero_point=t.zero_point,
        qmin=t.qmin,
        qmax=t.qmax,
    )


def _quantized_program(model, example_inputs, kernel_provider, calibration_samples):
    from ..export import _as_exported_program, is_pt2e_quantized, quantize

    if isinstance(model, torch.export.ExportedProgram) and is_pt2e_quantized(model):
        if calibration_samples is not None:
            raise ValueError("calibration_samples were given, but the model is already PT2E-quantized")
        return model
    if example_inputs is None:
        raise ValueError("example_inputs are needed to quantize a float model")
    return quantize(_as_exported_program(model, example_inputs), example_inputs,
                    kernel_provider=kernel_provider, calibration_samples=calibration_samples)


def _edge_program(model, example_inputs, kernel_provider, calibration_samples):
    from executorch.exir import to_edge

    from ..export import _stock_edge_compile_config

    quantized = _quantized_program(model, example_inputs, kernel_provider, calibration_samples)
    return to_edge(quantized, compile_config=_stock_edge_compile_config()).exported_program()


def program_to_air(
    model: "torch.nn.Module | torch.export.ExportedProgram",
    example_inputs: Optional[tuple[Any, ...]] = None,
    *,
    calibration_samples: Optional[Sequence[tuple[Any, ...]]] = None,
    name: str = "model",
) -> AirProgram:
    """Convert a whole model to heliaAOT AIR (the step before code generation).

    `model` may be an eager module or float ExportedProgram (quantized here with the ns quantizer, which
    needs example_inputs) or an already PT2E-quantized ExportedProgram (e.g. torch.export.load() of the
    program helia-torch's quantize() returns). heliaAOT's PT2E front end converts it. Raises
    NotFullyDelegableError if any operator would have to stay in ExecuTorch, and heliaAOT's
    UnsupportedProgramError if the program cannot be imported at all (it was traced without its weights).

    To convert the AIR with heliaAOT (codegen.convert_air), save the quantized program and set the
    configuration's `model.path` to that file: the plan names the model by it.
    """
    return _air_program(_edge_program(model, example_inputs, "ns", calibration_samples), name)


def _air_program(edge_program, name: str) -> AirProgram:
    """program_to_air() of an edge program; import_program() only reads it."""
    try:
        imported = import_program(edge_program, name=name)
    except UnsupportedProgramError as exc:
        if not exc.rejected:
            # Not an operator heliaAOT lacks: the program itself cannot be imported (traced without its
            # weights, say), and ExecuTorch could not delegate any of it either.
            raise
        raise NotFullyDelegableError(exc.rejected) from exc
    return AirProgram(
        air=imported.model,
        inputs=[_io_tensor(t) for t in imported.inputs],
        outputs=[_io_tensor(t) for t in imported.outputs],
    )


def golden_arrays(
    quantized: torch.export.ExportedProgram,
    inputs: Sequence[IoTensor],
    outputs: Sequence[IoTensor],
    test_inputs: Sequence[torch.Tensor],
) -> dict[str, Any]:
    """One test case for a compiled module, as heliaAOT's golden data: ``input_N`` and ``output_N`` int8 arrays.

    `test_inputs` are float tensors in the model's logical shapes. The inputs are quantized as the module's
    boundary is (IoTensor.quantize, which rounds as the target does). The expected outputs are what the model's
    reference kernels compute for those codes: the quantized program lowered for the ns provider without heliaAOT, which the module matches byte for
    byte. Running the quantized program in PyTorch instead would not do: its float arithmetic rounds a step or
    two differently from the integer kernels.

    Two operators' reference kernels round differently from the kernels on the device, by one step: an average
    pool on an exact tie, and a mean over a channels_last tensor. heliaAOT's default test tolerance of one step
    covers that step when the operator gives a model output; when later operators carry it on, they can widen it,
    and a correct module can then fail its test.
    """
    from ..export import export

    test_inputs = tuple(test_inputs)
    if len(test_inputs) != len(inputs):
        raise ValueError(f"the model has {len(inputs)} input(s), but {len(test_inputs)} test input(s) were given")
    for index, (spec, x) in enumerate(zip(inputs, test_inputs)):
        if tuple(x.shape) != tuple(spec.shape):
            raise ValueError(f"test input {index} has shape {tuple(x.shape)}, but the model's is {spec.shape}")
    codes = [spec.quantize(x) for spec, x in zip(inputs, test_inputs)]
    # The reference quantizes its inputs with the host's rounding, which differs from the target's near a tie
    # (IoTensor.quantize). Given the codes' own values, it quantizes them back to the same codes.
    on_codes = [spec.dequantize(q) for spec, q in zip(inputs, codes)]
    # The module's inputs are the leaves of the model's inputs (a tuple, a dict), in order, and the reference module
    # takes them in the model's structure.
    args, kwargs = torch.utils._pytree.tree_unflatten(on_codes, quantized.call_spec.in_spec)
    reference = export(quantized, args, kernel_provider="ns").edge_module
    # The reference module rebuilds the model's output structure (a dict, nested tuples); the module's outputs are
    # its leaves, in order.
    expected = torch.utils._pytree.tree_leaves(reference(*args, **kwargs))
    arrays = {f"input_{i}": q.numpy() for i, q in enumerate(codes)}
    arrays.update({f"output_{i}": spec.quantize(y).numpy() for i, (spec, y) in enumerate(zip(outputs, expected))})
    return arrays


def compile_model(
    model: "torch.nn.Module | torch.export.ExportedProgram",
    example_inputs: Optional[tuple[Any, ...]],
    options: HeliaAotOptions,
    *,
    name: Optional[str] = None,
    calibration_samples: Optional[Sequence[tuple[Any, ...]]] = None,
    test_inputs: Optional[Sequence[torch.Tensor]] = None,
) -> CompiledModel:
    """Compile a whole model to one heliaAOT NSX module, with no ExecuTorch runtime.

    Writes <options.output_dir>/<name>/ (a heliaAOT NSX module: call <name>_model_init() once, then fill
    the context's input tensors and call <name>_model_run()) plus <name>_io.json, the int8 boundary. `name`
    must be a C identifier; by default it is <options.module_prefix>_<digest>_0. The quantized program is saved
    as <options.output_dir>/<options.module_prefix>_<digest>.pt2, and heliaAOT's plan names the model by that file.
    The file is reproducible (see codegen.save_program), so compiling the same quantized model again gives the
    same name.

    With `test_inputs` (one float tensor per model input), the module also gets heliaAOT's test case, which runs
    those inputs and checks the outputs on the target. Its data is saved as <options.output_dir>/<name>_golden.npz
    (see golden_arrays) and given to heliaAOT as test.golden_data; a ``test`` entry in `options.extra` can set the
    test's other settings, such as its tolerance.
    """
    check_module_name(name)
    quantized = _quantized_program(model, example_inputs, "ns", calibration_samples)
    return _compile_quantized(quantized, _edge_program(quantized, None, "ns", None), options, name, test_inputs)


def check_module_name(name: Optional[str]) -> None:
    """Raise ValueError unless `name` (a module name; None takes the default) is a C identifier."""
    if name is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"module name {name!r} is not a C identifier")


def _compile_quantized(
    quantized, edge_program, options: HeliaAotOptions, name: Optional[str], test_inputs=None
) -> CompiledModel:
    """compile_model() of a quantized program whose edge program the caller already has (build() lowers a
    model to the edge dialect once, for either path)."""
    import numpy as np

    from .codegen import save_program

    program = _air_program(edge_program, name or "model")  # refuses a model it does not cover, writing nothing
    if callable(test_inputs):
        # Made only now that the model is a module (a delegate build has no test case, and reads no samples), and
        # before anything is written, so samples that cannot be read leave no file behind.
        test_inputs = test_inputs()
    source = save_program(quantized, options)  # the whole program: partition 0 of its file
    name = name or module_name_for(source, options.module_prefix)
    out_dir = Path(options.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # The module's lock covers the golden data as well as the module: another build of this module waits until
    # this one has published its file and kept it, or put the last good one back.
    with module_lock(out_dir, name):
        golden_data = staging = kept = None
        published = False  # whether <name>_golden.npz now holds this build's data
        generated = False  # whether the module is now this build's, whose test case its golden data matches
        if test_inputs is not None:
            arrays = golden_arrays(quantized, program.inputs, program.outputs, test_inputs)
            golden_data = out_dir / f"{name}_golden.npz"
            # heliaAOT reads the golden data under its final name, which its report and saved configuration
            # show. The last good module's file is kept as a hard link and put back if heliaAOT rejects this
            # build; the new one is written beside it and moved in atomically. Even a process killed outright
            # leaves a complete file there.
            staging = Path(tempfile.mkdtemp(prefix=f".{name}_golden.", dir=out_dir))
            # A string: the settings travel and are compared as JSON.
            test = {**options.extra.get("test", {}), "enabled": True, "golden_data": str(golden_data)}
            options = replace(options, extra={**options.extra, "test": test})
        try:
            if golden_data is not None:
                if golden_data.exists():
                    backup = staging / "kept.npz"
                    try:
                        os.link(golden_data, backup)
                    except OSError:  # a file system without hard links
                        shutil.copy2(golden_data, backup)
                    kept = backup  # only once complete: a failed copy is never put back
                np.savez(staging / "new.npz", **arrays)
                os.replace(staging / "new.npz", golden_data)
                published = True
            module_dir = generate_module(program.air, options, name, source, executorch_registration=False,
                                         locked=True)
            generated = True
            compiled = CompiledModel(name=name, module_dir=module_dir, inputs=program.inputs, outputs=program.outputs,
                                     air=program.air, golden_data=golden_data)
            compiled.write_manifest()
        except BaseException:
            if generated:
                # The module and its golden data are both this build's and stay together. Only the manifest is
                # missing, and the last build's would describe another module.
                (out_dir / name / f"{name}_io.json").unlink(missing_ok=True)
            elif published:  # undo only this build's file; before that, the last good one was never touched
                if kept is not None:
                    os.replace(kept, golden_data)
                else:
                    golden_data.unlink(missing_ok=True)
            raise
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
    return compiled
