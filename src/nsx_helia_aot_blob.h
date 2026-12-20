/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Bounds check for HeliaAotBackend's delegate blob (src/helia_aot_backend.cpp),
 * in C so the host tests can run the check the firmware runs.
 */

#ifndef NSX_HELIA_AOT_BLOB_H
#define NSX_HELIA_AOT_BLOB_H

#include <stddef.h>
#include <stdint.h>

/*
 * Whether a blob of `size` bytes holds the 8-byte contract of `num_inputs` +
 * `num_outputs` tensors from byte `offset` on. Counted in 64 bits: the counts
 * come from the blob, and neither their sum nor 8 times it may wrap.
 */
static inline int nsx_helia_aot_contract_fits(size_t size, size_t offset, uint32_t num_inputs,
                                              uint32_t num_outputs)
{
    if (offset > size) {
        return 0;
    }
    const uint64_t tensors = (uint64_t)num_inputs + (uint64_t)num_outputs;
    return tensors <= (uint64_t)((size - offset) / 8u);
}

/* ExecuTorch's ScalarType::Char: the only element type heliaAOT modules read and write. */
#define NSX_HELIA_AOT_SCALAR_TYPE_INT8 1u

/*
 * Whether a contract entry's element type is one a heliaAOT module takes. The
 * load checks byte counts against the module, but element types only against
 * the PTE, so a uint8 tensor of the right size would otherwise be read as int8.
 */
static inline int nsx_helia_aot_scalar_type_supported(uint8_t scalar_type)
{
    return scalar_type == NSX_HELIA_AOT_SCALAR_TYPE_INT8;
}

#endif /* NSX_HELIA_AOT_BLOB_H */
