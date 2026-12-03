#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

#include "py/obj.h"
#include "py/objlist.h"
#include "py/runtime.h"

#include "imlib.h"
#include "omv_cycles.h"
#include "pmu_armv8.h"
#include "py_helper.h"
#include "py_seeker_v7_pipeline.h"
#include "seeker_v7_proposal.h"

#define SEEKER_V7_DEFAULT_CELL_SIZE_PX 16
#define SEEKER_V7_DEFAULT_AREA_SIZE_PX 8
#define SEEKER_V7_DEFAULT_NMS_RADIUS_PX 16
#define SEEKER_V7_DEFAULT_NOISE_VARIANCE_PX2 16
#define SEEKER_V7_DEFAULT_MIN_SCORE_Z2_Q8 (4 << SEEKER_V7_SCORE_Q_BITS)
#define SEEKER_V7_DEFAULT_MAX_CANDIDATES 8

_Static_assert(__PMU_PRESENT && (__PMU_NUM_EVENTCNT >= 8),
               "seeker_v7 requires eight N6 PMU event counters");

typedef struct {
    uint32_t instructions_retired;
    uint32_t l1d_cache_refills;
    uint32_t bus_accesses;
    uint32_t mve_instructions_retired;
} py_seeker_v7_pmu_metrics_t;

static void py_seeker_v7_pmu_prepare(void) {
    static const uint16_t event_types[] = {
        ARM_PMU_INST_RETIRED,
        ARM_PMU_L1D_CACHE_REFILL,
        ARM_PMU_BUS_ACCESS,
        ARM_PMU_MVE_INST_RETIRED,
    };

    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    ARM_PMU_Disable();
    ARM_PMU_CNTR_Disable((1U << __PMU_NUM_EVENTCNT) - 1U);
    for (uint32_t event_index = 0; event_index < MP_ARRAY_SIZE(event_types); ++event_index) {
        uint32_t counter_index = event_index * 2U;
        ARM_PMU_Set_EVTYPER(counter_index, event_types[event_index]);
        ARM_PMU_Set_EVTYPER(counter_index + 1U, ARM_PMU_CHAIN);
    }
    ARM_PMU_EVCNTR_ALL_Reset();
    ARM_PMU_CNTR_Enable((1U << __PMU_NUM_EVENTCNT) - 1U);
}

static uint32_t py_seeker_v7_pmu_pair(uint32_t counter_index) {
    uint32_t low = ARM_PMU_Get_EVCNTR(counter_index) & PMU_EVCNTR_CNT_Msk;
    uint32_t high = ARM_PMU_Get_EVCNTR(counter_index + 1U) & PMU_EVCNTR_CNT_Msk;
    return (high << 16) | low;
}

static py_seeker_v7_pmu_metrics_t py_seeker_v7_pmu_stop(void) {
    ARM_PMU_Disable();
    py_seeker_v7_pmu_metrics_t metrics = {
        .instructions_retired = py_seeker_v7_pmu_pair(0),
        .l1d_cache_refills = py_seeker_v7_pmu_pair(2),
        .bus_accesses = py_seeker_v7_pmu_pair(4),
        .mve_instructions_retired = py_seeker_v7_pmu_pair(6),
    };
    return metrics;
}

static uint16_t py_seeker_v7_u16(mp_int_t value) {
    if ((value < 0) || (value > UINT16_MAX)) {
        mp_raise_ValueError(MP_ERROR_TEXT("integer argument out of range"));
    }
    return (uint16_t) value;
}

static uint8_t py_seeker_v7_u8(mp_int_t value) {
    if ((value < 0) || (value > UINT8_MAX)) {
        mp_raise_ValueError(MP_ERROR_TEXT("integer argument out of range"));
    }
    return (uint8_t) value;
}

static uint8_t py_seeker_v7_parse_scales(mp_obj_t scales_obj, seeker_v7_scale_t *scales) {
    size_t scale_count;
    mp_obj_t *scale_items;

    mp_obj_get_array(scales_obj, &scale_count, &scale_items);
    if ((scale_count == 0) || (scale_count > SEEKER_V7_MAX_SCALES)) {
        mp_raise_ValueError(MP_ERROR_TEXT("scales must contain 1 to 4 pairs"));
    }
    for (size_t scale_index = 0; scale_index < scale_count; ++scale_index) {
        mp_obj_t *diameters;
        mp_obj_get_array_fixed_n(scale_items[scale_index], 2, &diameters);
        scales[scale_index].core_diameter_px = py_seeker_v7_u16(mp_obj_get_int(diameters[0]));
        scales[scale_index].surround_diameter_px = py_seeker_v7_u16(mp_obj_get_int(diameters[1]));
    }
    return (uint8_t) scale_count;
}

static seeker_v7_config_t py_seeker_v7_config_from_args(
    const mp_arg_val_t *args,
    size_t area_size_index,
    size_t cell_size_index,
    size_t nms_radius_index,
    size_t noise_variance_index,
    size_t min_score_index,
    size_t max_candidates_index) {
    seeker_v7_config_t config = {
        .area_size_px = py_seeker_v7_u16(args[area_size_index].u_int),
        .cell_size_px = py_seeker_v7_u16(args[cell_size_index].u_int),
        .nms_radius_px = py_seeker_v7_u16(args[nms_radius_index].u_int),
        .noise_variance_px2 = py_seeker_v7_u16(args[noise_variance_index].u_int),
        .min_score_z2_q8 = py_seeker_v7_u16(args[min_score_index].u_int),
        .max_candidates = py_seeker_v7_u8(args[max_candidates_index].u_int),
    };
    return config;
}

// Return required workspace bytes for valid dimensions, scales, and configuration.
static mp_obj_t py_seeker_v7_workspace_bytes(size_t n_args, const mp_obj_t *pos_args, mp_map_t *kwargs) {
    enum {
        ARG_width_px,
        ARG_height_px,
        ARG_scales,
        ARG_area_size_px,
        ARG_cell_size_px,
        ARG_nms_radius_px,
        ARG_noise_variance_px2,
        ARG_min_score_z2_q8,
        ARG_max_candidates,
        ARG_grid,
    };
    static const mp_arg_t allowed_args[] = {
        { MP_QSTR_width_px, MP_ARG_REQUIRED | MP_ARG_INT, {.u_int = 0} },
        { MP_QSTR_height_px, MP_ARG_REQUIRED | MP_ARG_INT, {.u_int = 0} },
        { MP_QSTR_scales, MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_area_size_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_AREA_SIZE_PX} },
        { MP_QSTR_cell_size_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_CELL_SIZE_PX} },
        { MP_QSTR_nms_radius_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_NMS_RADIUS_PX} },
        { MP_QSTR_noise_variance_px2, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_NOISE_VARIANCE_PX2} },
        { MP_QSTR_min_score_z2_q8, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_MIN_SCORE_Z2_Q8} },
        { MP_QSTR_max_candidates, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_MAX_CANDIDATES} },
        { MP_QSTR_grid, MP_ARG_KW_ONLY | MP_ARG_BOOL, {.u_bool = false} },
    };
    mp_arg_val_t args[MP_ARRAY_SIZE(allowed_args)];
    seeker_v7_scale_t scales[SEEKER_V7_MAX_SCALES];

    mp_arg_parse_all(n_args, pos_args, kwargs, MP_ARRAY_SIZE(allowed_args), allowed_args, args);
    uint16_t width_px = py_seeker_v7_u16(args[ARG_width_px].u_int);
    uint16_t height_px = py_seeker_v7_u16(args[ARG_height_px].u_int);
    uint8_t scale_count = py_seeker_v7_parse_scales(args[ARG_scales].u_obj, scales);
    seeker_v7_config_t config = py_seeker_v7_config_from_args(
        args,
        ARG_area_size_px,
        ARG_cell_size_px,
        ARG_nms_radius_px,
        ARG_noise_variance_px2,
        ARG_min_score_z2_q8,
        ARG_max_candidates);
    size_t workspace_bytes = args[ARG_grid].u_bool
        ? seeker_v7_grid_workspace_bytes(
            width_px, height_px, scales, scale_count, &config)
        : seeker_v7_proposal_workspace_bytes(
            width_px, height_px, scales, scale_count, &config);

    if (workspace_bytes == 0) {
        mp_raise_ValueError(MP_ERROR_TEXT("invalid dimensions, scales, or configuration"));
    }
    return mp_obj_new_int_from_uint(workspace_bytes);
}
static MP_DEFINE_CONST_FUN_OBJ_KW(py_seeker_v7_workspace_bytes_obj, 3, py_seeker_v7_workspace_bytes);

static void py_seeker_v7_dict_store(mp_obj_t dict, qstr key, mp_obj_t value) {
    mp_obj_dict_store(dict, MP_OBJ_NEW_QSTR(key), value);
}

static mp_obj_t py_seeker_v7_candidates(
    const seeker_v7_candidate_t *candidates,
    uint8_t candidate_count) {
    mp_obj_t result = mp_obj_new_list(0, NULL);

    for (uint8_t candidate_index = 0; candidate_index < candidate_count; ++candidate_index) {
        const seeker_v7_candidate_t *candidate = &candidates[candidate_index];
        mp_obj_t fields[] = {
            mp_obj_new_int_from_uint(candidate->x_px),
            mp_obj_new_int_from_uint(candidate->y_px),
            mp_obj_new_int_from_uint(candidate->scale_index),
            mp_obj_new_int(candidate->polarity),
            mp_obj_new_int_from_uint(candidate->score_z2_q8),
            mp_obj_new_int(candidate->contrast_q8),
        };
        mp_obj_list_append(result, mp_obj_new_tuple(MP_ARRAY_SIZE(fields), fields));
    }
    return result;
}

// Scan one uncompressed grayscale image using caller-owned workspace.
static mp_obj_t py_seeker_v7_scan(size_t n_args, const mp_obj_t *pos_args, mp_map_t *kwargs) {
    enum {
        ARG_image,
        ARG_workspace,
        ARG_scales,
        ARG_roi,
        ARG_area_size_px,
        ARG_cell_size_px,
        ARG_nms_radius_px,
        ARG_noise_variance_px2,
        ARG_min_score_z2_q8,
        ARG_max_candidates,
        ARG_grid,
    };
    static const mp_arg_t allowed_args[] = {
        { MP_QSTR_image, MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_workspace, MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_scales, MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_roi, MP_ARG_KW_ONLY | MP_ARG_OBJ, {.u_rom_obj = MP_ROM_NONE} },
        { MP_QSTR_area_size_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_AREA_SIZE_PX} },
        { MP_QSTR_cell_size_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_CELL_SIZE_PX} },
        { MP_QSTR_nms_radius_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_NMS_RADIUS_PX} },
        { MP_QSTR_noise_variance_px2, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_NOISE_VARIANCE_PX2} },
        { MP_QSTR_min_score_z2_q8, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_MIN_SCORE_Z2_Q8} },
        { MP_QSTR_max_candidates, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = SEEKER_V7_DEFAULT_MAX_CANDIDATES} },
        { MP_QSTR_grid, MP_ARG_KW_ONLY | MP_ARG_BOOL, {.u_bool = false} },
    };
    mp_arg_val_t args[MP_ARRAY_SIZE(allowed_args)];
    seeker_v7_scale_t scales[SEEKER_V7_MAX_SCALES];
    seeker_v7_candidate_t candidates[SEEKER_V7_MAX_CANDIDATES];
    seeker_v7_metrics_t metrics;
    py_seeker_v7_pmu_metrics_t pmu_metrics;
    mp_buffer_info_t workspace;

    mp_arg_parse_all(n_args, pos_args, kwargs, MP_ARRAY_SIZE(allowed_args), allowed_args, args);
    image_t *image = py_helper_arg_to_image(
        args[ARG_image].u_obj, ARG_IMAGE_UNCOMPRESSED | ARG_IMAGE_GRAYSCALE);
    if ((image->w <= 0) || (image->w > UINT16_MAX) || (image->h <= 0) || (image->h > UINT16_MAX)) {
        mp_raise_ValueError(MP_ERROR_TEXT("image dimensions out of range"));
    }
    rectangle_t roi = py_helper_arg_to_roi(args[ARG_roi].u_obj, image);
    mp_get_buffer_raise(args[ARG_workspace].u_obj, &workspace, MP_BUFFER_WRITE);
    uint8_t scale_count = py_seeker_v7_parse_scales(args[ARG_scales].u_obj, scales);
    seeker_v7_config_t config = py_seeker_v7_config_from_args(
        args,
        ARG_area_size_px,
        ARG_cell_size_px,
        ARG_nms_radius_px,
        ARG_noise_variance_px2,
        ARG_min_score_z2_q8,
        ARG_max_candidates);

    py_seeker_v7_pmu_prepare();
    ARM_PMU_Enable();
    uint32_t started_cycles = omv_cycles_now();
    size_t stride_bytes = image_line_size(image);
    seeker_v7_status_t status = args[ARG_grid].u_bool
        ? seeker_v7_grid_scan(
            image->data + (size_t) roi.y * stride_bytes + roi.x,
            (uint16_t) roi.w,
            (uint16_t) roi.h,
            stride_bytes,
            scales,
            scale_count,
            &config,
            workspace.buf,
            workspace.len,
            candidates,
            SEEKER_V7_MAX_CANDIDATES,
            &metrics)
        : seeker_v7_proposal_scan(
            image->data + (size_t) roi.y * stride_bytes + roi.x,
            (uint16_t) roi.w,
            (uint16_t) roi.h,
            stride_bytes,
            scales,
            scale_count,
            &config,
            workspace.buf,
            workspace.len,
            candidates,
            SEEKER_V7_MAX_CANDIDATES,
            &metrics);
    uint32_t proposal_cycles = omv_cycles_now() - started_cycles;
    pmu_metrics = py_seeker_v7_pmu_stop();

    if (status == SEEKER_V7_INVALID_ARGUMENT) {
        mp_raise_ValueError(MP_ERROR_TEXT("invalid dimensions, scales, or configuration"));
    }
    if (status == SEEKER_V7_WORKSPACE_TOO_SMALL) {
        mp_raise_ValueError(MP_ERROR_TEXT("workspace is too small"));
    }
    if (status != SEEKER_V7_OK) {
        mp_raise_msg(&mp_type_RuntimeError, MP_ERROR_TEXT("proposal scan failed"));
    }
    for (uint8_t candidate_index = 0u;
         candidate_index < metrics.candidate_count; ++candidate_index) {
        candidates[candidate_index].x_px = (uint16_t)(
            candidates[candidate_index].x_px + roi.x);
        candidates[candidate_index].y_px = (uint16_t)(
            candidates[candidate_index].y_px + roi.y);
    }

    mp_obj_t result = mp_obj_new_dict(23);
    py_seeker_v7_dict_store(result, MP_QSTR_candidates,
                            py_seeker_v7_candidates(candidates, metrics.candidate_count));
    mp_obj_t scan_roi[] = {
        mp_obj_new_int(roi.x), mp_obj_new_int(roi.y),
        mp_obj_new_int(roi.w), mp_obj_new_int(roi.h),
    };
    py_seeker_v7_dict_store(result, MP_QSTR_scan_roi,
                            mp_obj_new_tuple(MP_ARRAY_SIZE(scan_roi), scan_roi));
    py_seeker_v7_dict_store(result, MP_QSTR_proposal_cycles,
                            mp_obj_new_int_from_uint(proposal_cycles));
    py_seeker_v7_dict_store(result, MP_QSTR_proposal_us,
                            mp_obj_new_int_from_uint(omv_cycles_to_us(proposal_cycles)));
    py_seeker_v7_dict_store(result, MP_QSTR_pixels_evaluated,
                            mp_obj_new_int_from_uint(metrics.pixels_evaluated));
    py_seeker_v7_dict_store(result, MP_QSTR_provisional_peaks,
                            mp_obj_new_int_from_uint(metrics.provisional_peaks));
    py_seeker_v7_dict_store(result, MP_QSTR_exact_scores_evaluated,
                            mp_obj_new_int_from_uint(metrics.exact_scores_evaluated));
    py_seeker_v7_dict_store(result, MP_QSTR_setup_cycles,
                            mp_obj_new_int_from_uint(metrics.setup_cycles));
    py_seeker_v7_dict_store(result, MP_QSTR_extrema_cycles,
                            mp_obj_new_int_from_uint(metrics.extrema_cycles));
    py_seeker_v7_dict_store(result, MP_QSTR_sparse_cycles,
                            mp_obj_new_int_from_uint(metrics.sparse_cycles));
    py_seeker_v7_dict_store(result, MP_QSTR_exact_cycles,
                            mp_obj_new_int_from_uint(metrics.exact_cycles));
    py_seeker_v7_dict_store(result, MP_QSTR_nms_cycles,
                            mp_obj_new_int_from_uint(metrics.nms_cycles));
    py_seeker_v7_dict_store(result, MP_QSTR_threshold_hits,
                            mp_obj_new_int_from_uint(metrics.threshold_hits));
    py_seeker_v7_dict_store(result, MP_QSTR_populated_cells,
                            mp_obj_new_int_from_uint(metrics.populated_cells));
    py_seeker_v7_dict_store(result, MP_QSTR_workspace_peak_bytes,
                            mp_obj_new_int_from_uint(metrics.workspace_peak_bytes));
    py_seeker_v7_dict_store(result, MP_QSTR_source_bytes_read,
                            mp_obj_new_int_from_ull(metrics.source_bytes_read));
    py_seeker_v7_dict_store(result, MP_QSTR_cpu_hz,
                            mp_obj_new_int_from_uint(OMV_CPU_FREQ_HZ));
    py_seeker_v7_dict_store(result, MP_QSTR_scale_count,
                            mp_obj_new_int_from_uint(scale_count));
    py_seeker_v7_dict_store(result, MP_QSTR_grid,
                            mp_obj_new_bool(args[ARG_grid].u_bool));
    py_seeker_v7_dict_store(result, MP_QSTR_instructions_retired,
                            mp_obj_new_int_from_uint(pmu_metrics.instructions_retired));
    py_seeker_v7_dict_store(result, MP_QSTR_l1d_cache_refills,
                            mp_obj_new_int_from_uint(pmu_metrics.l1d_cache_refills));
    py_seeker_v7_dict_store(result, MP_QSTR_bus_accesses,
                            mp_obj_new_int_from_uint(pmu_metrics.bus_accesses));
    py_seeker_v7_dict_store(result, MP_QSTR_mve_instructions_retired,
                            mp_obj_new_int_from_uint(pmu_metrics.mve_instructions_retired));
    return result;
}
static MP_DEFINE_CONST_FUN_OBJ_KW(py_seeker_v7_scan_obj, 3, py_seeker_v7_scan);

// Report compile-time limits and accelerator support for this firmware.
static mp_obj_t py_seeker_v7_capabilities(void) {
    mp_obj_t result = mp_obj_new_dict(7);
    py_seeker_v7_dict_store(result, MP_QSTR_cpu_hz, mp_obj_new_int_from_uint(OMV_CPU_FREQ_HZ));
    py_seeker_v7_dict_store(result, MP_QSTR_max_scales, MP_OBJ_NEW_SMALL_INT(SEEKER_V7_MAX_SCALES));
    py_seeker_v7_dict_store(result, MP_QSTR_max_candidates, MP_OBJ_NEW_SMALL_INT(SEEKER_V7_MAX_CANDIDATES));
    py_seeker_v7_dict_store(result, MP_QSTR_max_diameter_px, MP_OBJ_NEW_SMALL_INT(SEEKER_V7_MAX_DIAMETER_PX));
    py_seeker_v7_dict_store(result, MP_QSTR_score_q_bits, MP_OBJ_NEW_SMALL_INT(SEEKER_V7_SCORE_Q_BITS));
    py_seeker_v7_dict_store(result, MP_QSTR_pmu_event_counters, MP_OBJ_NEW_SMALL_INT(__PMU_NUM_EVENTCNT));
#if defined(__ARM_FEATURE_MVE)
    py_seeker_v7_dict_store(result, MP_QSTR_mve, mp_const_true);
#else
    py_seeker_v7_dict_store(result, MP_QSTR_mve, mp_const_false);
#endif
    return result;
}
static MP_DEFINE_CONST_FUN_OBJ_0(py_seeker_v7_capabilities_obj, py_seeker_v7_capabilities);

static const mp_rom_map_elem_t seeker_v7_module_globals_table[] = {
    { MP_ROM_QSTR(MP_QSTR___name__), MP_ROM_QSTR(MP_QSTR_seeker_v7) },
    { MP_ROM_QSTR(MP_QSTR_workspace_bytes), MP_ROM_PTR(&py_seeker_v7_workspace_bytes_obj) },
    { MP_ROM_QSTR(MP_QSTR_scan), MP_ROM_PTR(&py_seeker_v7_scan_obj) },
    { MP_ROM_QSTR(MP_QSTR_capabilities), MP_ROM_PTR(&py_seeker_v7_capabilities_obj) },
    { MP_ROM_QSTR(MP_QSTR_Pipeline), MP_ROM_PTR(&py_seeker_v7_pipeline_type) },
};

static MP_DEFINE_CONST_DICT(seeker_v7_module_globals, seeker_v7_module_globals_table);

const mp_obj_module_t seeker_v7_user_cmodule = {
    .base = { &mp_type_module },
    .globals = (mp_obj_dict_t *) &seeker_v7_module_globals,
};

MP_REGISTER_MODULE(MP_QSTR_seeker_v7, seeker_v7_user_cmodule);
