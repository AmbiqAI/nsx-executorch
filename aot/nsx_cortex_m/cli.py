# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# helia-torch: command-line export tool for the nsx-executorch runtime.
#
# The compile input is a `.pt2` file — the artifact `torch.export.save()`
# produces. That keeps the CLI file-in/file-out (like helia-aot) and avoids
# executing arbitrary model code: the user runs torch.export in their own
# training environment, then hands the serialized program to this tool.
#
# A float32 .pt2 is PT2E-quantized here (--calibrate) before lowering; an
# already-INT8 .pt2 skips quantization and goes straight to kernel matching.
# Both take the same export() path as the Python API. --no-quantize lowers a
# float .pt2 as it is, in its own dtype, on ExecuTorch's portable kernels.
#
# With the ns provider and heliaAOT installed (the helia-aot extra), compile
# uses heliaAOT by default (--helia-aot auto): a model heliaAOT fully covers
# becomes one plain heliaAOT module with no ExecuTorch runtime, and any other
# model a PTE that delegates the parts heliaAOT supports. --helia-aot module /
# delegate force one path (module fails on a model heliaAOT does not fully
# cover); --helia-aot off lowers to the cortex_m kernels only.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_pt2(path: Path):
    import torch

    # Deserialization resolves quantized_decomposed.* ops for INT8 programs,
    # which only exist once torchao's PT2E op library is registered.
    import torchao.quantization.pt2e  # noqa: F401

    exported = torch.export.load(str(path))
    args, kwargs = exported.example_inputs
    if kwargs:
        raise SystemExit(
            f"{path}: exported program takes keyword inputs {sorted(kwargs)}; "
            "helia-torch supports positional tensor inputs only."
        )
    non_tensor = [
        f"argument {index} ({type(arg).__name__})"
        for index, arg in enumerate(args)
        if not isinstance(arg, torch.Tensor)
    ]
    if non_tensor:
        raise SystemExit(
            f"{path}: exported program takes non-tensor inputs "
            f"({', '.join(non_tensor)}); helia-torch supports positional "
            "tensor inputs only."
        )
    return exported, tuple(args)


def _calibration(spec: str, example: tuple, limit: "int | None" = None) -> list[tuple]:
    """The samples ``spec`` names, 'random:N' or an .npz of batches; with ``limit``, only the first ``limit``,
    without generating or reading the rest."""
    import torch

    if spec.startswith("random:"):
        count = int(spec.split(":", 1)[1])
        if limit is not None:
            count = min(count, limit)
        samples = []
        for index in range(count):
            generator = torch.Generator().manual_seed(index)
            samples.append(
                tuple(
                    torch.randn(tensor.shape, generator=generator).to(
                        memory_format=(
                            torch.channels_last
                            if tensor.dim() == 4 and not tensor.is_contiguous()
                            else torch.contiguous_format
                        )
                    )
                    for tensor in example
                )
            )
        return samples

    import numpy as np

    path = Path(spec)
    if not path.is_file():
        raise SystemExit(f"calibration file not found: {path}")
    if len(example) != 1:
        raise SystemExit("npz calibration currently supports single-input models")
    archive = np.load(path)
    keys = sorted(archive.files)
    samples = []
    for key in keys:
        if limit is not None and len(samples) >= limit:
            break
        batch = archive[key]
        if batch.shape[1:] != tuple(example[0].shape[1:]):
            raise SystemExit(
                f"{path}:{key} has shape {batch.shape}, expected "
                f"(N, *{tuple(example[0].shape[1:])})"
            )
        for row in batch[: None if limit is None else limit - len(samples)]:
            # With a limit, copied: a view would keep the whole batch in memory for the few rows used.
            row = row if limit is None else row.copy()
            samples.append((torch.from_numpy(row[None, ...]).float(),))
    return samples


def _helia_aot_unusable() -> "str | None":
    """Why heliaAOT cannot compile PyTorch models here, or None when it can.

    helia-torch converts through heliaAOT's PT2E front end (helia_aot.converters.pt2e), first released in
    heliaAOT 1.14: an older heliaAOT is installed but cannot be used.
    """
    import importlib.util

    if importlib.util.find_spec("helia_aot") is None:
        return "heliaAOT is not installed"
    try:
        front_end = importlib.util.find_spec("helia_aot.converters.pt2e")
    except ModuleNotFoundError:  # no helia_aot.converters either
        front_end = None
    if front_end is None:
        return (
            "the installed heliaAOT has no PyTorch front end, which heliaAOT 1.14 added "
            "(install the helia-aot extra: helia-torch[helia-aot])"
        )
    return None


def _module_name(value: str) -> str:
    """--name: a plain heliaAOT module's name, which must be a C identifier."""
    import re

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise argparse.ArgumentTypeError(f"{value!r} is not a C identifier")
    return value


def _helia_aot_mode(args: argparse.Namespace) -> str:
    """The --helia-aot mode to run: auto, module, delegate or off."""
    mode = args.helia_aot
    if mode == "off":
        return mode
    if args.provider != "ns":
        if mode == "auto":
            return "off"
        raise SystemExit(
            f"--helia-aot {mode} needs --provider ns (heliaAOT links ns-cmsis-nn)."
        )
    unusable = _helia_aot_unusable()
    if unusable is not None:
        if mode == "auto":
            print(
                f"note: {unusable}, so the model is lowered to the cortex_m kernels only.",
                file=sys.stderr,
            )
            return "off"
        raise SystemExit(
            f"--helia-aot {mode} needs heliaAOT, and {unusable}."
        )
    return mode


def _write_pte(result, output: Path, provider: str, quantized: bool = True) -> None:
    from .manifest import load_sidecar, lowering_report

    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_pte(output)  # sidecar written alongside
    manifest = load_sidecar(output)
    print(f"wrote {output} and {output}.json")
    print(lowering_report(manifest))
    if not quantized:
        print(
            "note: the model is not quantized, so every operator runs on the portable kernels "
            "in the model's own dtype. Build its firmware with NSX_EXECUTORCH_PORTABLE_RELAXED_MATH=OFF.",
            file=sys.stderr,
        )
    elif manifest["operators"]["portable"] and provider == "ns":
        print(
            "note: portable ops above stayed on the standard float kernels "
            "(an NS qualifier declined them); see the ns lowering rules.",
            file=sys.stderr,
        )


def _test_case_sample(spec: str, example: tuple) -> tuple:
    """The one stimulus of --test-case: the first sample of ``spec``, without making or reading the others."""
    if not spec.startswith("random:") and example and example[0].shape[0] != 1:
        # An .npz row is one sample of batch 1, which a model exported at another batch size cannot take.
        raise SystemExit(
            f"--test-case {spec}: an .npz gives samples with a batch of 1, but the model was exported with input "
            f"shape {tuple(example[0].shape)}; export it at batch 1, or use random:N"
        )
    samples = _calibration(spec, example, limit=1)
    if not samples:
        raise SystemExit(f"--test-case {spec}: no sample to run (an empty .npz, a batch with no rows, or random:0)")
    return samples[0]


def _compile_with_helia_aot(args, quantized, example, mode: str, output: Path) -> "int | None":
    """Compile the quantized program with heliaAOT and return the exit code, or None when --helia-aot auto
    should lower it without heliaAOT."""
    from helia_aot.errors import HeliaAotError

    from .helia_aot import HeliaAotOptions, ModuleSettingsError, NotFullyDelegableError, build

    options = HeliaAotOptions(output_dir=args.helia_aot_dir or output.parent, debug_program=args.debug_program)
    if args.platform is not None:
        options.platform = args.platform
    test_inputs = (lambda: _test_case_sample(args.test_case, example)) if args.test_case is not None else None
    try:
        built = build(
            quantized, example, options, mode=mode, name=args.name, int8_io=args.int8_io, test_inputs=test_inputs
        )
    except NotFullyDelegableError as exc:
        raise SystemExit(
            f"{args.model}: --helia-aot module needs a model heliaAOT fully covers.\n{exc}\n"
            "Use --helia-aot auto or delegate to run the rest in ExecuTorch."
        ) from None
    except (HeliaAotError, ModuleSettingsError) as exc:
        # ModuleSettingsError: the output directory holds this model's modules, generated with other settings,
        # which an earlier PTE uses. They are left as they are.
        if mode != "auto":
            raise SystemExit(f"{args.model}: heliaAOT could not compile the model.\n{exc}") from None
        # auto must not do worse than no heliaAOT at all: the model still lowers to the cortex_m kernels.
        print(
            f"note: heliaAOT could not compile {args.model}, so the model is lowered to the cortex_m kernels "
            f"only.\n  {exc}",
            file=sys.stderr,
        )
        return None

    if built.mode == "module":
        compiled = built.compiled
        print(
            f"heliaAOT covers the whole model: wrote the module {compiled.module_dir} "
            f"and its I/O contract {compiled.module_dir / (compiled.name + '_io.json')} "
            "(no PTE; the application calls the module directly)"
        )
        if compiled.golden_data is not None:
            print(
                f"test case: {compiled.name}_test_case_init() and {compiled.name}_test_case_run() check the "
                f"module against {compiled.golden_data}"
            )
        if args.int8_io:
            print("note: --int8-io has no effect on a module, whose I/O is always int8.", file=sys.stderr)
        # A PTE from an earlier build at this output would otherwise stay, still matching its sidecar, and a firmware
        # build could take it for this model.
        from .manifest import sidecar_path

        # Only files: with -o out/net and --name net, the output path is the module just written.
        stale = [path for path in (output, sidecar_path(output)) if path.is_file()]
        for path in stale:
            path.unlink()
        if stale:
            print(
                f"note: removed {' and '.join(str(path) for path in stale)} from an earlier build: this model is "
                "a module, not a PTE.",
                file=sys.stderr,
            )
        return 0

    if args.test_case is not None:
        print("note: --test-case has no effect on a PTE: only a plain heliaAOT module has a test case.",
              file=sys.stderr)
    if args.name is not None:
        print("note: --name names a plain heliaAOT module; the delegate's modules keep their own names.",
              file=sys.stderr)
    if built.rejected:
        print(
            f"heliaAOT does not cover {len(built.rejected)} node(s) of the model, so the model is a PTE "
            "that delegates the rest to heliaAOT:",
            file=sys.stderr,
        )
        for node, reason in built.rejected.items():
            print(f"  {node}: {reason}", file=sys.stderr)
    _write_pte(built.export_result, output, args.provider)
    print(f"heliaAOT modules: {options.output_dir}")
    return 0


def _note_unused_helia_aot_options(args: argparse.Namespace) -> None:
    """Say which heliaAOT options a build without heliaAOT (--helia-aot off, or auto falling back) ignores."""
    unused = [
        flag
        for flag, given in (
            ("--test-case", args.test_case is not None),
            ("--name", args.name is not None),
            ("--platform", args.platform is not None),
            ("--helia-aot-dir", args.helia_aot_dir is not None),
            ("--debug-program", args.debug_program),
        )
        if given
    ]
    if unused:
        print(f"note: {', '.join(unused)} only apply(ies) to heliaAOT, which this build does not use.",
              file=sys.stderr)


def _cmd_compile(args: argparse.Namespace) -> int:
    from . import export, is_pt2e_quantized, quantize

    exported, example = _load_pt2(args.model)
    if args.no_quantize and not is_pt2e_quantized(exported):
        return _compile_unquantized(args, exported, example)
    mode = _helia_aot_mode(args)
    if is_pt2e_quantized(exported):
        if args.calibrate is not None:
            raise SystemExit(
                f"{args.model} is already PT2E-quantized; --calibrate only "
                "applies when helia-torch performs the quantization."
            )
        calibration = None
    else:
        calibration = _calibration(args.calibrate or "random:8", example)
    output = args.output or args.model.with_suffix(".pte")
    if mode != "off":
        # Quantized once, for heliaAOT and for the cortex_m-only fallback alike.
        if calibration is not None:
            exported = quantize(exported, example, kernel_provider=args.provider, calibration_samples=calibration)
            calibration = None
        code = _compile_with_helia_aot(args, exported, example, mode, output)
        if code is not None:
            return code
    _note_unused_helia_aot_options(args)
    result = export(
        exported,
        example,
        kernel_provider=args.provider,
        calibration_samples=calibration,
        int8_io=args.int8_io,
    )
    _write_pte(result, output, args.provider)
    return 0


def _compile_unquantized(args: argparse.Namespace, exported, example) -> int:
    """compile --no-quantize of a float model: a PTE in the model's own dtype, without heliaAOT."""
    from . import export

    needs_int8 = [
        flag
        for flag, given in (
            ("--calibrate", args.calibrate is not None),
            ("--int8-io", args.int8_io),
            (f"--helia-aot {args.helia_aot}", args.helia_aot in ("module", "delegate")),
            # heliaAOT's own outputs, which a float model does not get.
            ("--test-case", args.test_case is not None),
            ("--name", args.name is not None),
            ("--platform", args.platform is not None),
            ("--helia-aot-dir", args.helia_aot_dir is not None),
            ("--debug-program", args.debug_program),
        )
        if given
    ]
    if needs_int8:
        raise SystemExit(
            f"{args.model} is a float model and --no-quantize keeps it that way, but "
            f"{', '.join(needs_int8)} needs an int8 model (heliaAOT's PyTorch front end imports quantized int8 programs only)."
        )
    import warnings

    from .export import RelaxedMathWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RelaxedMathWarning)  # _write_pte prints the same advice as a note
        result = export(exported, example, kernel_provider=args.provider, quantize_model=False)
    _write_pte(result, args.output or args.model.with_suffix(".pte"), args.provider, quantized=False)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from .manifest import load_sidecar

    manifest = load_sidecar(args.model, verify=not args.no_verify)
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from .manifest import load_sidecar, lowering_report

    manifest = load_sidecar(args.model, verify=not args.no_verify)
    print(lowering_report(manifest))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="helia-torch",
        description="Export PyTorch models for the nsx-executorch Cortex-M runtime.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compile_parser = subparsers.add_parser(
        "compile",
        help=(
            "Quantize (if float, unless --no-quantize) and lower a torch.export .pt2 "
            "file to a .pte + sidecar; INT8 .pt2 inputs are lowered as-is"
        ),
    )
    compile_parser.add_argument(
        "model", type=Path, help="Input .pt2 (torch.export.save), float32 or INT8"
    )
    compile_parser.add_argument(
        "--provider",
        choices=("arm", "ns"),
        default="ns",
        help="CMSIS-NN kernel provider to lower for (default: ns)",
    )
    compile_parser.add_argument(
        "--calibrate",
        default=None,
        help=(
            "Quantization calibration for float inputs: 'random:N' or an "
            ".npz of sample batches (default: random:8); invalid for "
            "already-quantized inputs"
        ),
    )
    compile_parser.add_argument(
        "--no-quantize",
        action="store_true",
        help=(
            "Do not quantize a float model: lower it in its own dtype (float32, or float16 / "
            "bfloat16 if the model was cast before torch.export) on ExecuTorch's portable "
            "kernels, without heliaAOT. --calibrate, --int8-io, --helia-aot module / "
            "delegate and heliaAOT's --test-case, --name and --debug-program need an int8 "
            "model; an already-quantized .pt2 lowers as usual"
        ),
    )
    compile_parser.add_argument(
        "--int8-io",
        action="store_true",
        help=(
            "Serialize the method with int8 tensor I/O (like an int8 TFLite "
            "model) instead of the default float32 boundary; the host must "
            "then quantize inputs / dequantize outputs itself"
        ),
    )
    compile_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output .pte path (default: the model's path with .pte); a heliaAOT module "
        "build writes no PTE",
    )
    compile_parser.add_argument(
        "--helia-aot",
        choices=("auto", "module", "delegate", "off"),
        default="auto",
        help=(
            "How heliaAOT runs the model (ns provider). auto (default): a plain heliaAOT "
            "module with no ExecuTorch runtime when heliaAOT covers every operator, "
            "otherwise a PTE delegating the parts it covers; falls back to off when "
            "heliaAOT is not installed. module: always a plain module, an error if "
            "heliaAOT does not cover the model. delegate: always a PTE. off: no heliaAOT."
        ),
    )
    compile_parser.add_argument(
        "--helia-aot-dir",
        type=Path,
        default=None,
        help="Directory for the generated heliaAOT modules (default: the output's directory)",
    )
    compile_parser.add_argument(
        "--name",
        type=_module_name,
        default=None,
        help="C name of a plain heliaAOT module (default: haot_<digest>_0, from the saved program's SHA-256)",
    )
    compile_parser.add_argument(
        "--platform",
        default=None,
        help="heliaAOT platform to generate for (default: heliaAOT's Apollo510 platform)",
    )
    compile_parser.add_argument(
        "--test-case",
        nargs="?",
        const="random:1",
        default=None,
        metavar="SAMPLES",
        help=(
            "Give a plain heliaAOT module a test case that runs one input and checks the outputs on the "
            "target: <name>_test_case_run(). The input is the first sample of SAMPLES, 'random:N' (the "
            "default) or an .npz of sample batches as for --calibrate; the expected outputs are computed "
            "here and saved as <name>_golden.npz"
        ),
    )
    compile_parser.add_argument(
        "--debug-program",
        action="store_true",
        help="Also save the quantized program with its debug metadata, as haot_<digest>.debug.pt2",
    )
    compile_parser.set_defaults(func=_cmd_compile)

    for name, func, help_text in (
        ("inspect", _cmd_inspect, "Print a compiled model's sidecar manifest as JSON"),
        ("report", _cmd_report, "Print a compiled model's kernel lowering report"),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("model", type=Path, help="Compiled .pte (with .pte.json sidecar)")
        sub.add_argument(
            "--no-verify", action="store_true", help="Skip the sidecar/PTE SHA-256 check"
        )
        sub.set_defaults(func=func)

    args = parser.parse_args(argv)
    from .export import MissingKernelError

    try:
        return args.func(args)
    except MissingKernelError as exc:
        raise SystemExit(f"{getattr(args, 'model', '')}: {exc}") from None


if __name__ == "__main__":
    raise SystemExit(main())
