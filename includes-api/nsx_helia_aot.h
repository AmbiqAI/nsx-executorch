/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Registry between heliaAOT-generated model modules and nsx-executorch's
 * HeliaAotBackend (NSX_EXECUTORCH_ENABLE_HELIA_AOT=ON).
 *
 * helia-torch's helia-aot delegate writes one NSX module per delegated
 * partition. Each carries a small generated <name>_et_registration.c that
 * calls nsx_helia_aot_register() from a constructor; the PTE's delegate blob
 * names the module, and the backend looks it up here at Method load.
 */

#ifndef NSX_HELIA_AOT_H
#define NSX_HELIA_AOT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* How many modules the registry holds: one per delegated partition of every
 * PTE the firmware runs. Set with the CMake option
 * NSX_EXECUTORCH_HELIA_AOT_MAX_MODELS. */
#ifndef NSX_HELIA_AOT_MAX_MODELS
#define NSX_HELIA_AOT_MAX_MODELS 8
#endif

typedef struct nsx_helia_aot_model {
    /* Module name, as recorded in the delegate blob. */
    const char *name;
    uint32_t num_inputs;
    uint32_t num_outputs;
    /* <name>_model_init / <name>_model_run on the module's context; 0 on success. */
    int32_t (*init)(void);
    int32_t (*run)(void);
    /* Data of model input / output `index` in the module's context; NULL when out of range. */
    void *(*input)(uint32_t index);
    void *(*output)(uint32_t index);
    /* Bytes of model input / output `index` once init() has run; 0 when out of range.
     * HeliaAotBackend refuses a PTE whose tensor contract does not match. */
    size_t (*input_size)(uint32_t index);
    size_t (*output_size)(uint32_t index);
} nsx_helia_aot_model_t;

/* 0 on success, -1 when the table is full, -2 for a NULL or unnamed model.
 * Registering a name the table holds again replaces its entry; registering a
 * name the full table turned away returns -1 again. */
int nsx_helia_aot_register(const nsx_helia_aot_model_t *model);

/* The registered model called `name`, or NULL. */
const nsx_helia_aot_model_t *nsx_helia_aot_find(const char *name);

/* How many modules the full table turned away. The table remembers as many
 * of them as its capacity, so a module registered again counts once; past
 * that, each further registration counts. Modules register from
 * constructors, before anything can report a failure, so HeliaAotBackend
 * reports this when a PTE names a module the table turned away. */
unsigned nsx_helia_aot_dropped(void);

/* How many nsx_helia_aot_find() calls found no module because the full table
 * had turned that module away. A name that was never registered is not
 * counted, unless more modules were turned away than the table's capacity,
 * when the registry can no longer tell. run_once() compares it before and
 * after loading a method to report a full registry only when that method
 * named a module the table turned away. */
unsigned nsx_helia_aot_missed_while_full(void);

/* The table's capacity, NSX_HELIA_AOT_MAX_MODELS as the registry was built. */
unsigned nsx_helia_aot_capacity(void);

#ifdef __cplusplus
}
#endif

#endif /* NSX_HELIA_AOT_H */
