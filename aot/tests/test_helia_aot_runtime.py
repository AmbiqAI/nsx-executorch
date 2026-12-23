# SPDX-FileCopyrightText: 2026 Ambiq
#
# SPDX-License-Identifier: Apache-2.0
#
# The helia-aot delegate's parts that need no heliaAOT: the delegate blob, the
# compile specs and the C module registry. Kept apart from test_helia_aot.py,
# which skips without heliaAOT's PT2E front end, so they run wherever the
# package installs.

import shutil
import subprocess
from pathlib import Path

import pytest

from nsx_cortex_m.helia_aot import DelegateBlob, HeliaAotOptions, TensorContract
from nsx_cortex_m.helia_aot.codegen import compile_specs_for, options_from_specs

REPO = Path(__file__).resolve().parents[2]


def test_blob_round_trip():
    blob = DelegateBlob("haot_0123456789", (TensorContract(1, 490),), (TensorContract(1, 12), TensorContract(6, 48)))
    packed = blob.pack()
    assert packed[:4] == b"HAOT" and len(packed) % 4 == 0
    assert DelegateBlob.unpack(packed) == blob


def test_a_module_name_the_runtime_cannot_read_fails_the_export():
    # src/helia_aot_backend.cpp reads names of up to 63 bytes; a longer one must not reach a device.
    assert DelegateBlob("m" * 63, (), ()).pack()
    with pytest.raises(ValueError, match="shorter module_prefix"):
        DelegateBlob("m" * 64, (), ()).pack()


def test_the_options_travel_in_the_compile_specs(tmp_path):
    # HeliaAotBackend.preprocess() rebuilds its options from the specs alone.
    opts = HeliaAotOptions(output_dir=tmp_path, platform="apollo510_evb", module_prefix="kws",
                           extra={"module": {"schedule": "static"}})
    back = options_from_specs(compile_specs_for(opts))
    assert (back.output_dir, back.platform, back.module_prefix, back.extra) == (
        tmp_path, "apollo510_evb", "kws", {"module": {"schedule": "static"}})


def test_the_registry_counts_the_modules_it_turned_away(tmp_path):
    # Modules register from constructors, where nothing can report a failure: the registry keeps the count for
    # HeliaAotBackend to report when a PTE names a module it cannot find.
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no host C compiler")
    main = tmp_path / "main.c"
    main.write_text(
        '#include "nsx_helia_aot.h"\n'
        "int main(void) {\n"
        '    static const nsx_helia_aot_model_t a = {.name = "a"}, b = {.name = "b"}, c = {.name = "c"};\n'
        "    if (nsx_helia_aot_register(&a) != 0 || nsx_helia_aot_register(&b) != 0) return 1;\n"
        "    if (nsx_helia_aot_register(&a) != 0 || nsx_helia_aot_dropped() != 0) return 2;\n"
        "    if (nsx_helia_aot_register(&c) != -1 || nsx_helia_aot_dropped() != 1) return 3;\n"
        '    if (nsx_helia_aot_find("c") != 0 || nsx_helia_aot_capacity() != 2) return 4;\n'
        # A lookup that misses while the table is full is counted, so the runtime can tell whether the method it
        # loads named a module the table turned away. A lookup that finds its module is not.
        "    if (nsx_helia_aot_missed_while_full() != 1) return 5;\n"
        '    if (nsx_helia_aot_find("a") == 0 || nsx_helia_aot_missed_while_full() != 1) return 6;\n'
        "    return 0;\n"
        "}\n"
    )
    exe = tmp_path / "registry"
    subprocess.run([
        cc, "-std=c11", "-DNSX_HELIA_AOT_MAX_MODELS=2", f"-I{REPO / 'includes-api'}", str(main),
        str(REPO / "src" / "nsx_helia_aot_registry.c"), "-o", str(exe),
    ], check=True)
    assert subprocess.run([str(exe)]).returncode == 0


def test_a_module_that_was_never_linked_is_not_a_full_registry(tmp_path):
    # Once the table has turned one module away, a lookup for a module the firmware never linked is still a
    # missing module: a larger registry would not load it.
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no host C compiler")
    main = tmp_path / "main.c"
    main.write_text(
        '#include "nsx_helia_aot.h"\n'
        "int main(void) {\n"
        '    static const nsx_helia_aot_model_t a = {.name = "a"}, b = {.name = "b"}, c = {.name = "c"};\n'
        "    if (nsx_helia_aot_register(&a) != 0 || nsx_helia_aot_register(&b) != -1) return 1;\n"
        # The same module turned away again is still one module turned away.
        "    if (nsx_helia_aot_register(&b) != -1 || nsx_helia_aot_dropped() != 1) return 2;\n"
        '    if (nsx_helia_aot_find("never_linked") != 0 || nsx_helia_aot_missed_while_full() != 0) return 3;\n'
        '    if (nsx_helia_aot_find("b") != 0 || nsx_helia_aot_missed_while_full() != 1) return 4;\n'
        # More turned away than the table keeps names for: a missing name may be one of them.
        "    if (nsx_helia_aot_register(&c) != -1 || nsx_helia_aot_dropped() != 2) return 5;\n"
        '    if (nsx_helia_aot_find("never_linked") != 0 || nsx_helia_aot_missed_while_full() != 2) return 6;\n'
        "    return 0;\n"
        "}\n"
    )
    exe = tmp_path / "registry"
    subprocess.run([
        cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-DNSX_HELIA_AOT_MAX_MODELS=1", f"-I{REPO / 'includes-api'}",
        str(main), str(REPO / "src" / "nsx_helia_aot_registry.c"), "-o", str(exe),
    ], check=True)
    assert subprocess.run([str(exe)]).returncode == 0


def test_a_registry_that_was_never_full_counts_no_misses(tmp_path):
    # A module the PTE names but the firmware does not link is a missing module, not a full registry.
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no host C compiler")
    main = tmp_path / "main.c"
    main.write_text(
        '#include "nsx_helia_aot.h"\n'
        "int main(void) {\n"
        '    if (nsx_helia_aot_find("absent") != 0) return 1;\n'
        "    return nsx_helia_aot_missed_while_full() == 0 ? 0 : 2;\n"
        "}\n"
    )
    exe = tmp_path / "registry"
    subprocess.run([
        cc, "-std=c11", f"-I{REPO / 'includes-api'}", str(main), str(REPO / "src" / "nsx_helia_aot_registry.c"),
        "-o", str(exe),
    ], check=True)
    assert subprocess.run([str(exe)]).returncode == 0


@pytest.mark.parametrize(("num_inputs", "num_outputs", "size", "fits"), [
    (1, 1, 32, True),               # 16-byte header, 16 bytes of contract
    (1, 1, 31, False),              # one byte short
    (1 << 29, 0, 24, False),        # 8 * 2^29 wraps to 0 in 32 bits
    (0xFFFFFFFF, 1, 24, False),     # the count's sum wraps to 0
    (0xFFFFFFFF, 0xFFFFFFFF, 24, False),
])
def test_the_blob_bounds_check_counts_without_wrapping(tmp_path, num_inputs, num_outputs, size, fits):
    # src/helia_aot_backend.cpp checks a blob's tensor counts against its size with this function; counts come
    # from the blob, so neither their sum nor 8 times it may wrap.
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no host C compiler")
    main = tmp_path / "main.c"
    main.write_text(
        '#include "nsx_helia_aot_blob.h"\n'
        "int main(void) {\n"
        f"    return nsx_helia_aot_contract_fits({size}u, 16u, {num_inputs}u, {num_outputs}u) ? 0 : 1;\n"
        "}\n"
    )
    exe = tmp_path / "fits"
    subprocess.run([cc, "-std=c11", f"-I{REPO / 'src'}", str(main), "-o", str(exe)], check=True)
    assert (subprocess.run([str(exe)]).returncode == 0) == fits


@pytest.mark.parametrize(("scalar_type", "accepted"), [(1, True), (0, False), (2, False), (6, False)])
def test_the_runtime_accepts_only_int8_contract_entries(tmp_path, scalar_type, accepted):
    # heliaAOT modules read and write signed int8 (ExecuTorch's ScalarType::Char, 1). The runtime checks each
    # tensor against the PTE's contract and the byte counts against the module, so a contract of uint8 (Byte, 0)
    # tensors of the right size would otherwise pass both checks and be read as int8.
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no host C compiler")
    main = tmp_path / "main.c"
    main.write_text(
        '#include "nsx_helia_aot_blob.h"\n'
        f"int main(void) {{ return nsx_helia_aot_scalar_type_supported({scalar_type}u) ? 0 : 1; }}\n"
    )
    exe = tmp_path / "types"
    subprocess.run([cc, "-std=c11", f"-I{REPO / 'src'}", str(main), "-o", str(exe)], check=True)
    assert (subprocess.run([str(exe)]).returncode == 0) == accepted


class _FakeMsvcrt:
    """msvcrt.locking() as Windows behaves: raises the errors given, then locks."""

    LK_LOCK, LK_UNLCK = 1, 0

    def __init__(self, *errors):
        self.errors, self.calls = list(errors), 0

    def locking(self, fileno, mode, nbytes):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)


def test_the_windows_module_lock_waits_again_after_a_timeout(tmp_path):
    # msvcrt.locking() gives up after 10 s of contention with EDEADLOCK: another export holds the lock, so wait on.
    import errno

    from nsx_cortex_m.helia_aot.codegen import _lock_with_msvcrt

    timeout = getattr(errno, "EDEADLOCK", errno.EDEADLK)
    msvcrt = _FakeMsvcrt(OSError(timeout, "Resource deadlock avoided"), OSError(timeout, "Resource deadlock avoided"))
    with open(tmp_path / ".m.lock", "a+b") as lock:
        _lock_with_msvcrt(lock, msvcrt)
    assert msvcrt.calls == 3


def test_the_windows_module_lock_raises_other_errors(tmp_path):
    # Any other error will not go away by waiting: retrying it would hang the export.
    import errno

    from nsx_cortex_m.helia_aot.codegen import _lock_with_msvcrt

    msvcrt = _FakeMsvcrt(OSError(errno.EBADF, "Bad file descriptor"))
    with open(tmp_path / ".m.lock", "a+b") as lock, pytest.raises(OSError, match="Bad file descriptor"):
        _lock_with_msvcrt(lock, msvcrt)
    assert msvcrt.calls == 1
