/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Fixed-size registry of heliaAOT modules for HeliaAotBackend (see
 * includes-api/nsx_helia_aot.h). Filled from constructors before main(), read
 * at Method load; no locking needed on a single-threaded bare-metal target.
 */

#include "nsx_helia_aot.h"

#include <stddef.h>
#include <string.h>

static const nsx_helia_aot_model_t *s_models[NSX_HELIA_AOT_MAX_MODELS];
static unsigned s_count;
static unsigned s_dropped;
static unsigned s_missed_while_full;
/* The models the full table turned away, the first NSX_HELIA_AOT_MAX_MODELS of them: a lookup that misses is a full
 * registry only when it names one of these. Registrations are static, so the pointers stay valid. */
static const nsx_helia_aot_model_t *s_dropped_models[NSX_HELIA_AOT_MAX_MODELS];

static int dropped_by_name(const char *name)
{
    const unsigned kept = s_dropped < NSX_HELIA_AOT_MAX_MODELS ? s_dropped : NSX_HELIA_AOT_MAX_MODELS;
    for (unsigned i = 0; i < kept; ++i) {
        if (strcmp(s_dropped_models[i]->name, name) == 0) {
            return 1;
        }
    }
    /* More were turned away than were kept: any missing name may be one of the rest. */
    return s_dropped > NSX_HELIA_AOT_MAX_MODELS;
}

int nsx_helia_aot_register(const nsx_helia_aot_model_t *model)
{
    if (model == NULL || model->name == NULL || model->name[0] == '\0') {
        return -2;
    }
    for (unsigned i = 0; i < s_count; ++i) {
        if (strcmp(s_models[i]->name, model->name) == 0) {
            s_models[i] = model;
            return 0;
        }
    }
    if (s_count >= NSX_HELIA_AOT_MAX_MODELS) {
        const unsigned kept = s_dropped < NSX_HELIA_AOT_MAX_MODELS ? s_dropped : NSX_HELIA_AOT_MAX_MODELS;
        for (unsigned i = 0; i < kept; ++i) {
            if (strcmp(s_dropped_models[i]->name, model->name) == 0) {
                return -1; /* the same module again: one module turned away */
            }
        }
        if (s_dropped < NSX_HELIA_AOT_MAX_MODELS) {
            s_dropped_models[s_dropped] = model;
        }
        ++s_dropped;
        return -1;
    }
    s_models[s_count++] = model;
    return 0;
}

const nsx_helia_aot_model_t *nsx_helia_aot_find(const char *name)
{
    if (name == NULL) {
        return NULL;
    }
    for (unsigned i = 0; i < s_count; ++i) {
        if (strcmp(s_models[i]->name, name) == 0) {
            return s_models[i];
        }
    }
    if (s_dropped > 0 && dropped_by_name(name)) {
        ++s_missed_while_full;
    }
    return NULL;
}

unsigned nsx_helia_aot_missed_while_full(void)
{
    return s_missed_while_full;
}

unsigned nsx_helia_aot_dropped(void)
{
    return s_dropped;
}

unsigned nsx_helia_aot_capacity(void)
{
    return NSX_HELIA_AOT_MAX_MODELS;
}
