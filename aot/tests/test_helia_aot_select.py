# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# build() and `helia-torch compile --helia-aot`: a model heliaAOT fully covers becomes a plain heliaAOT module
# (no ExecuTorch runtime), any other model a PTE delegating what heliaAOT covers; module / delegate / off
# override that, and forcing a module on a model heliaAOT does not fully cover is an error.

import importlib
import importlib.util
import json

import pytest
import torch

# helia-torch converts through heliaAOT's PT2E front end (heliaAOT 1.14 and later); without it these tests skip.
pytest.importorskip("helia_aot.converters.pt2e")

from nsx_cortex_m import quantize  # noqa: E402
from nsx_cortex_m.cli import main  # noqa: E402
from nsx_cortex_m.helia_aot import HeliaAotOptions, NotFullyDelegableError, build  # noqa: E402
from nsx_cortex_m.manifest import load_sidecar  # noqa: E402


class ConvRelu(torch.nn.Module):
    """Fully covered by heliaAOT."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 8, 3, padding=1)

    def forward(self, x):
        return torch.relu(self.conv(x))


class ConvSigmoidConv(torch.nn.Module):
    """Mixed: aten.sigmoid has no AIR mapping, so it stays in ExecuTorch between two delegated convolutions."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Conv2d(4, 8, 1)
        self.b = torch.nn.Conv2d(8, 8, 1)

    def forward(self, x):
        return self.b(torch.sigmoid(self.a(x)))


def _inputs():
    torch.manual_seed(0)
    return (torch.randn(1, 4, 6, 6).to(memory_format=torch.channels_last),)


def _quantized(model):
    torch.manual_seed(0)
    inputs = _inputs()
    return quantize(model.eval(), inputs, kernel_provider="ns", calibration_samples=[_inputs() for _ in range(4)])


def _options(out_dir):
    # Generated for apollo4p_evb and compiled on the host, as in test_helia_aot.py.
    return HeliaAotOptions(output_dir=out_dir, platform="apollo4p_evb")


@pytest.fixture()
def covered_pt2(tmp_path):
    path = tmp_path / "covered.pt2"
    torch.export.save(_quantized(ConvRelu()), path)
    return path


@pytest.fixture()
def mixed_pt2(tmp_path):
    path = tmp_path / "mixed.pt2"
    torch.export.save(_quantized(ConvSigmoidConv()), path)
    return path


# -- build() ----------------------------------------------------------------------------------------------------


def test_auto_builds_a_module_when_helia_aot_covers_the_model(tmp_path):
    built = build(_quantized(ConvRelu()), _inputs(), _options(tmp_path), name="net")
    assert built.mode == "module" and built.export_result is None and built.rejected == {}
    assert built.compiled.module_dir == tmp_path / "net"
    assert (tmp_path / "net" / "nsx-module.yaml").is_file()


def test_auto_delegates_a_mixed_model(tmp_path):
    built = build(_quantized(ConvSigmoidConv()), _inputs(), _options(tmp_path))
    assert built.mode == "delegate" and built.compiled is None
    assert "aten.sigmoid has no AIR mapping" in built.rejected.get("aten_sigmoid_default", "")
    ops = built.export_result.edge_ops
    assert any("sigmoid" in op for op in ops), ops


def test_auto_quantizes_a_float_model_once(tmp_path):
    built = build(ConvRelu().eval(), _inputs(), _options(tmp_path), calibration_samples=[_inputs()])
    assert built.mode == "module"


def test_forced_delegate_on_a_covered_model(tmp_path):
    built = build(_quantized(ConvRelu()), _inputs(), _options(tmp_path), mode="delegate")
    assert built.mode == "delegate" and built.rejected == {}


def test_forced_module_on_a_mixed_model_is_an_error(tmp_path):
    with pytest.raises(NotFullyDelegableError):
        build(_quantized(ConvSigmoidConv()), _inputs(), _options(tmp_path), mode="module")
    assert not any(tmp_path.iterdir()), "nothing is generated for a refused model"


def test_unknown_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mode must be one of"):
        build(_quantized(ConvRelu()), _inputs(), _options(tmp_path), mode="fastest")


# -- the CLI ----------------------------------------------------------------------------------------------------


def _compile(pt2, tmp_path, *extra):
    return main(["compile", str(pt2), "-o", str(tmp_path / "out" / "model.pte"), "--platform", "apollo4p_evb",
                 *extra])


def test_cli_default_writes_a_module_and_no_pte(covered_pt2, tmp_path, capsys):
    assert _compile(covered_pt2, tmp_path, "--name", "net") == 0
    out = tmp_path / "out"
    assert (out / "net" / "nsx-module.yaml").is_file()
    assert json.loads((out / "net" / "net_io.json").read_text())["module"] == "net"
    assert not (out / "model.pte").exists()
    assert "covers the whole model" in capsys.readouterr().out


def test_cli_module_removes_the_pte_an_earlier_build_left_at_its_output(covered_pt2, mixed_pt2, tmp_path, capsys):
    out = tmp_path / "out"
    assert _compile(mixed_pt2, tmp_path) == 0
    assert (out / "model.pte").is_file() and (out / "model.pte.json").is_file()
    assert _compile(covered_pt2, tmp_path) == 0
    assert not (out / "model.pte").exists() and not (out / "model.pte.json").exists()
    assert "removed" in capsys.readouterr().err


def test_cli_module_named_as_its_output_keeps_the_module(covered_pt2, tmp_path, capsys):
    # -o out/net with --name net: the path a PTE would have is the module's own directory, which is not stale.
    out = tmp_path / "out"
    assert main(["compile", str(covered_pt2), "-o", str(out / "net"), "--platform", "apollo4p_evb",
                 "--name", "net"]) == 0
    assert (out / "net" / "nsx-module.yaml").is_file()
    assert "removed" not in capsys.readouterr().err


def test_cli_default_compiles_a_float_sequential_model(tmp_path, capsys):
    # nn.Sequential names its input `input`, which a copy of the program renamed, and saving the copy failed:
    # the default crashed on a model that compiles with --helia-aot off.
    model = torch.nn.Sequential(torch.nn.Conv2d(4, 8, 3, padding=1), torch.nn.ReLU()).eval()
    path = tmp_path / "sequential.pt2"
    torch.export.save(torch.export.export(model, _inputs(), strict=True), path)
    assert _compile(path, tmp_path, "--name", "net", "--calibrate", "random:4") == 0
    assert (tmp_path / "out" / "net" / "nsx-module.yaml").is_file()
    assert "covers the whole model" in capsys.readouterr().out


def test_cli_default_delegates_a_mixed_model(mixed_pt2, tmp_path, capsys):
    assert _compile(mixed_pt2, tmp_path) == 0
    manifest = load_sidecar(tmp_path / "out" / "model.pte")
    assert manifest["requires_helia_aot"] and len(manifest["helia_aot_modules"]) == 2
    for entry in manifest["helia_aot_modules"]:
        assert (tmp_path / "out" / entry["module"] / "nsx-module.yaml").is_file()
    assert "aten_sigmoid_default" in capsys.readouterr().err


def test_cli_delegate_overrides_a_covered_model(covered_pt2, tmp_path):
    assert _compile(covered_pt2, tmp_path, "--helia-aot", "delegate") == 0
    manifest = load_sidecar(tmp_path / "out" / "model.pte")
    assert manifest["requires_helia_aot"] and len(manifest["helia_aot_modules"]) == 1


def test_cli_module_on_a_mixed_model_is_an_error(mixed_pt2, tmp_path):
    with pytest.raises(SystemExit, match="fully covers") as info:
        _compile(mixed_pt2, tmp_path, "--helia-aot", "module")
    assert "aten_sigmoid_default" in str(info.value)
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_cli_off_lowers_without_helia_aot(covered_pt2, tmp_path):
    assert _compile(covered_pt2, tmp_path, "--helia-aot", "off") == 0
    manifest = load_sidecar(tmp_path / "out" / "model.pte")
    assert not manifest["requires_helia_aot"]
    assert any("conv" in op for op in manifest["operators"]["cortex_m"] + manifest["operators"]["cortex_m_ns"])


def test_cli_helia_aot_dir(covered_pt2, tmp_path):
    assert _compile(covered_pt2, tmp_path, "--name", "net", "--helia-aot-dir", str(tmp_path / "modules")) == 0
    assert (tmp_path / "modules" / "net" / "nsx-module.yaml").is_file()


def test_cli_arm_provider(covered_pt2, tmp_path):
    # auto quietly means off for the arm provider; an explicit heliaAOT mode is an error.
    assert _compile(covered_pt2, tmp_path, "--provider", "arm") == 0
    assert not load_sidecar(tmp_path / "out" / "model.pte")["requires_helia_aot"]
    with pytest.raises(SystemExit, match="needs --provider ns"):
        _compile(covered_pt2, tmp_path, "--provider", "arm", "--helia-aot", "delegate")


def test_cli_without_helia_aot_installed(covered_pt2, tmp_path, monkeypatch, capsys):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "helia_aot" else real(name, *a))
    assert _compile(covered_pt2, tmp_path) == 0
    assert not load_sidecar(tmp_path / "out" / "model.pte")["requires_helia_aot"]
    assert "heliaAOT is not installed" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="needs heliaAOT"):
        _compile(covered_pt2, tmp_path, "--helia-aot", "module")


def _no_converters(name):
    # What find_spec does for a submodule whose parent package is missing: it imports the parent, and raises.
    raise ModuleNotFoundError(f"No module named {name.rpartition('.')[0]!r}")


@pytest.mark.parametrize("missing", [lambda name: None, _no_converters], ids=["no_pt2e", "no_converters"])
def test_cli_with_a_helia_aot_that_has_no_pytorch_front_end(missing, covered_pt2, tmp_path, monkeypatch, capsys):
    # A heliaAOT before 1.14 is importable but has no helia_aot.converters.pt2e (or no helia_aot.converters at all):
    # auto must fall back to the cortex_m kernels as it does without heliaAOT, not fail on the import.
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *a: missing(name) if name == "helia_aot.converters.pt2e" else real(name, *a),
    )
    assert _compile(covered_pt2, tmp_path) == 0
    assert not load_sidecar(tmp_path / "out" / "model.pte")["requires_helia_aot"]
    assert "no PyTorch front end" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="no PyTorch front end"):
        _compile(covered_pt2, tmp_path, "--helia-aot", "delegate")


def test_cli_prints_where_the_io_contract_is(covered_pt2, tmp_path, capsys):
    assert _compile(covered_pt2, tmp_path, "--name", "net") == 0
    printed = capsys.readouterr().out
    contract = tmp_path / "out" / "net" / "net_io.json"
    assert contract.is_file() and str(contract) in printed.replace("\n", "")


def test_cli_test_case_gives_a_module_its_golden_data(covered_pt2, tmp_path, capsys):
    assert _compile(covered_pt2, tmp_path, "--name", "net", "--test-case") == 0
    out = tmp_path / "out"
    assert (out / "net_golden.npz").is_file() and (out / "net" / "src" / "net_test_case.c").is_file()
    assert "net_test_case_run()" in capsys.readouterr().out


def test_cli_test_case_on_a_pte_is_a_note(mixed_pt2, tmp_path, capsys):
    assert _compile(mixed_pt2, tmp_path, "--test-case") == 0
    assert "--test-case has no effect on a PTE" in capsys.readouterr().err
    assert not list((tmp_path / "out").glob("*_golden.npz"))


@pytest.mark.parametrize("mode", [("--helia-aot", "off"), ("--provider", "arm")])
def test_cli_heliaaot_options_without_heliaaot_are_a_note(covered_pt2, tmp_path, capsys, mode):
    # Off by request, or auto falling back (the arm provider): the PTE is written, and the heliaAOT-only options say
    # they went unused instead of being dropped silently.
    assert _compile(covered_pt2, tmp_path, *mode, "--test-case", "--name", "net", "--debug-program") == 0
    err = capsys.readouterr().err
    assert "--test-case, --name, --platform, --debug-program only apply(ies) to heliaAOT" in err
    assert (tmp_path / "out" / "model.pte").is_file()
    assert not list((tmp_path / "out").glob("*_golden.npz"))


def _fail_module_build(monkeypatch):
    """Make heliaAOT refuse to generate any module (the whole model as one, or a delegate's partition)."""
    from helia_aot.errors import InvalidConfigError

    from nsx_cortex_m.helia_aot import backend, standalone

    calls = []

    def generate(*args, **kwargs):
        calls.append(kwargs.get("executorch_registration", True))
        raise InvalidConfigError("the model does not fit the platform")

    monkeypatch.setattr(standalone, "generate_module", generate)
    monkeypatch.setattr(backend, "generate_module", generate)
    return calls


def test_auto_reports_why_helia_aot_cannot_compile_a_covered_model(tmp_path, monkeypatch):
    # As a delegate, a covered model is one partition, the same model: auto does not convert it again.
    from helia_aot.errors import InvalidConfigError

    calls = _fail_module_build(monkeypatch)
    with pytest.raises(InvalidConfigError, match="does not fit the platform"):
        build(_quantized(ConvRelu()), _inputs(), _options(tmp_path))
    assert calls == [False]


def test_cli_auto_lowers_without_helia_aot_when_it_cannot_compile_the_model(covered_pt2, tmp_path, monkeypatch, capsys):
    # auto must not do worse than no heliaAOT at all; the explicit modes report the failure.
    _fail_module_build(monkeypatch)
    assert _compile(covered_pt2, tmp_path) == 0
    assert not load_sidecar(tmp_path / "out" / "model.pte")["requires_helia_aot"]
    assert "does not fit the platform" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="heliaAOT could not compile the model"):
        _compile(covered_pt2, tmp_path, "--helia-aot", "delegate")


def test_cli_auto_lowers_without_helia_aot_when_its_modules_were_built_with_other_settings(mixed_pt2, tmp_path,
                                                                                        capsys):
    # A module is named for its program, so rebuilding into the same directory for another platform would replace
    # the module an earlier PTE uses, and is refused. auto then lowers without heliaAOT; the explicit modes say why.
    # Either way the earlier module is left as it was.
    out = tmp_path / "out"
    assert _compile(mixed_pt2, tmp_path, "--helia-aot", "delegate") == 0
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file() and p.parent != out}
    capsys.readouterr()
    assert _compile(mixed_pt2, tmp_path, "--helia-aot", "auto", "--platform", "apollo510_evb") == 0
    assert not load_sidecar(out / "model.pte")["requires_helia_aot"]
    assert "'apollo4p_evb'" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="'apollo4p_evb'"):
        _compile(mixed_pt2, tmp_path, "--helia-aot", "delegate", "--platform", "apollo510_evb")
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file() and p.parent != out} == before


def test_cli_auto_lowers_without_helia_aot_over_a_delegate_module_of_the_same_name(covered_pt2, tmp_path, capsys):
    # A module build named like a delegate's module (--name) would replace the module a PTE uses. With a test case
    # its settings name the golden data, which the settings check must compare like any other setting, so auto
    # lowers without heliaAOT instead of failing on the comparison.
    out = tmp_path / "out"
    assert _compile(covered_pt2, tmp_path, "--helia-aot", "delegate") == 0
    (delegate_module,) = [p.name for p in out.iterdir() if p.is_dir()]
    capsys.readouterr()
    assert _compile(covered_pt2, tmp_path, "--helia-aot", "auto", "--name", delegate_module,
                    "--test-case", "random:1") == 0
    assert not load_sidecar(out / "model.pte")["requires_helia_aot"]
    assert "heliaAOT could not compile" in capsys.readouterr().err


def test_cli_module_named_like_a_delegate_module_with_the_same_settings_is_refused(covered_pt2, tmp_path, capsys):
    # Even with the same platform and settings, a module build would replace a delegate module's code and drop
    # the registration a PTE needs to run it: refused in the explicit modes, and auto lowers without heliaAOT.
    out = tmp_path / "out"
    assert _compile(covered_pt2, tmp_path, "--helia-aot", "delegate") == 0
    (delegate_module,) = [p for p in out.iterdir() if p.is_dir()]
    before = {p: p.read_bytes() for p in delegate_module.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit, match="delegate module"):
        _compile(covered_pt2, tmp_path, "--helia-aot", "module", "--name", delegate_module.name)
    capsys.readouterr()
    assert _compile(covered_pt2, tmp_path, "--helia-aot", "auto", "--name", delegate_module.name) == 0
    assert not load_sidecar(out / "model.pte")["requires_helia_aot"]
    assert "delegate module" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in delegate_module.rglob("*") if p.is_file()} == before


def test_auto_lowers_a_model_to_the_edge_dialect_once(tmp_path, monkeypatch):
    # The coverage check and the delegate share one edge program.
    import executorch.exir

    export_module = importlib.import_module("nsx_cortex_m.export")

    real, calls = executorch.exir.to_edge, []

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(executorch.exir, "to_edge", counting)
    monkeypatch.setattr(export_module, "to_edge", counting)
    built = build(_quantized(ConvSigmoidConv()), _inputs(), _options(tmp_path))
    assert built.mode == "delegate" and len(calls) == 1


class UnusedInput(torch.nn.Module):
    """Every operator is covered, but a heliaAOT module has no input the model does not read."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 8, 3, padding=1)

    def forward(self, x, unused):
        return torch.relu(self.conv(x))


def test_auto_delegates_a_model_helia_aot_refuses_only_at_its_boundary(tmp_path):
    inputs = _inputs() + _inputs()
    quantized = quantize(UnusedInput().eval(), inputs, kernel_provider="ns", calibration_samples=[inputs])
    built = build(quantized, inputs, _options(tmp_path))
    assert built.mode == "delegate"
    assert built.rejected == {"unused": "input unused is not used; a heliaAOT module has no such input"}
    assert built.export_result.edge_ops  # the convolution is delegated, the input stays the PTE's


def test_a_module_name_that_is_not_a_c_identifier_is_refused_before_anything_runs(tmp_path, covered_pt2, capsys):
    with pytest.raises(ValueError, match="not a C identifier"):
        build(_quantized(ConvRelu()), _inputs(), _options(tmp_path), name="kws-v1")
    with pytest.raises(SystemExit):
        _compile(covered_pt2, tmp_path, "--name", "kws-v1")
    assert "not a C identifier" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_program_traced_without_its_weights_is_not_reported_as_uncovered_operators(tmp_path):
    # heliaAOT refuses a program with fake weights with no node to name: that is its own error, not
    # "0 nodes cannot be compiled", and no reason to try the delegate.
    from executorch.exir.program._fake_program import get_fake_program
    from helia_aot.errors import UnsupportedProgramError

    with pytest.raises(UnsupportedProgramError, match="holds no data"):
        build(get_fake_program(_quantized(ConvRelu())), _inputs(), _options(tmp_path))
    assert not any(tmp_path.iterdir())


def test_convert_air_needs_the_models_file_and_leaves_the_configuration_alone(tmp_path):
    from helia_aot import ConvertArgs
    from helia_aot.errors import InvalidConfigError

    from nsx_cortex_m.helia_aot.codegen import convert_air
    from nsx_cortex_m.helia_aot.standalone import program_to_air

    quantized = _quantized(ConvRelu())
    with pytest.raises(InvalidConfigError, match="needs model.path to name the file"):
        convert_air(program_to_air(quantized).air, ConvertArgs())  # model.path left at its default
    saved = tmp_path / "model.pt2"
    torch.export.save(quantized, saved)
    cfg = ConvertArgs.model_validate({
        "model": {"path": str(saved)},  # the saved program: heliaAOT's plan names the model by it
        "module": {"path": str(tmp_path / "out"), "name": "net", "prefix": "net"},
        "platform": {"name": "apollo4p_evb"},
        "force": True,
        "verbose": 0,
    })
    before = cfg.model_dump(mode="json")
    for _ in range(2):  # a configuration can be used again: the semantic rules go on a copy
        air = program_to_air(quantized).air
        convert_air(air, cfg)
    assert cfg.model_dump(mode="json") == before



def test_a_test_case_takes_its_one_sample_without_making_or_reading_the_others(tmp_path):
    # --test-case uses the first sample of SAMPLES: a large random:N or .npz must not be materialised to get it.
    import numpy as np

    from nsx_cortex_m.cli import _calibration

    example = (torch.zeros(1, 4, 8, 8),)
    assert len(_calibration("random:1000", example, limit=1)) == 1
    # The second batch has a shape the model cannot take; reading it would fail.
    path = tmp_path / "samples.npz"
    np.savez(path, a=np.zeros((3, 4, 8, 8), np.float32), b=np.zeros((2, 5, 5), np.float32))
    (first,) = _calibration(str(path), example, limit=1)
    assert tuple(first[0].shape) == (1, 4, 8, 8)
    with pytest.raises(SystemExit, match="has shape"):
        _calibration(str(path), example)


def test_a_test_case_sample_does_not_keep_its_npz_batch_in_memory(tmp_path, monkeypatch):
    # The one sample of --test-case is held while the module compiles: a view of its batch would keep every row.
    import gc
    import weakref

    import numpy as np

    from nsx_cortex_m import cli

    path = tmp_path / "samples.npz"
    np.savez(path, a=np.zeros((3, 4, 8, 8), np.float32))
    batches, load = [], np.load

    class Recording:
        def __init__(self, archive):
            self.archive, self.files = archive, archive.files

        def __getitem__(self, key):
            batch = self.archive[key]
            batches.append(weakref.ref(batch))
            return batch

    monkeypatch.setattr(np, "load", lambda *a, **k: Recording(load(*a, **k)))
    (first,) = cli._calibration(str(path), (torch.zeros(1, 4, 8, 8),), limit=1)
    gc.collect()
    assert batches and all(ref() is None for ref in batches), "the batch outlives the sample taken from it"
    assert tuple(first[0].shape) == (1, 4, 8, 8)


def test_cli_test_case_with_no_sample_is_an_error(covered_pt2, tmp_path):
    import numpy as np

    empty = tmp_path / "empty.npz"
    np.savez(empty)
    for spec in (str(empty), "random:0"):
        with pytest.raises(SystemExit, match="no sample to run"):
            _compile(covered_pt2, tmp_path, "--test-case", spec)
    assert not list((tmp_path / "out").glob("*.pt2")), "nothing is written before the samples are read"


def test_cli_test_case_samples_are_not_read_for_a_pte(covered_pt2, mixed_pt2, tmp_path, capsys):
    # A delegate build has no test case, forced or chosen by auto: a sample file it would never use must not stop it.
    missing = str(tmp_path / "missing.npz")
    assert _compile(covered_pt2, tmp_path / "forced", "--helia-aot", "delegate", "--test-case", missing) == 0
    assert _compile(mixed_pt2, tmp_path / "auto", "--test-case", missing) == 0
    assert capsys.readouterr().err.count("--test-case has no effect on a PTE") == 2


def test_cli_npz_test_case_for_a_model_exported_at_batch_2_is_an_error(tmp_path):
    # An .npz holds samples of batch 1; a module exported at another batch size cannot take one as its stimulus.
    import numpy as np

    torch.manual_seed(0)
    example = (torch.randn(2, 4, 6, 6).to(memory_format=torch.channels_last),)
    quantized = quantize(ConvRelu().eval(), example, kernel_provider="ns",
                         calibration_samples=[(torch.randn(2, 4, 6, 6),) for _ in range(4)])
    pt2 = tmp_path / "batch2.pt2"
    torch.export.save(quantized, pt2)
    samples = tmp_path / "samples.npz"
    np.savez(samples, a=np.zeros((3, 4, 6, 6), np.float32))
    with pytest.raises(SystemExit, match=r"batch of 1.*\(2, 4, 6, 6\)"):
        _compile(pt2, tmp_path, "--test-case", str(samples))
    assert not list((tmp_path / "out").glob("*.pt2")), "nothing is written before the samples are refused"
    # random:N samples take the example's shape, so they still work.
    assert _compile(pt2, tmp_path / "random", "--name", "net", "--test-case", "random:1") == 0
