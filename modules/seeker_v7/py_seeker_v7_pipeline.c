#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "py/obj.h"
#include "py/objtuple.h"
#include "py/runtime.h"

#include "imlib.h"
#include "omv_cycles.h"
#include "py_helper.h"
#include "py_ml.h"
#include "py_seeker_v7_pipeline.h"
#include "seeker_v7_proposal.h"

#define SEEKER_V7_PIPELINE_MAX_CONFIRM_FRAMES 8u
#define SEEKER_V7_PIPELINE_MODEL_SIZE_PX 160u
#define SEEKER_V7_PIPELINE_YOLO_FIELDS 5u

typedef enum {
    SEEKER_V7_PIPELINE_ACQUIRE = 0,
    SEEKER_V7_PIPELINE_TRACK = 1,
    SEEKER_V7_PIPELINE_REACQUIRE = 2,
} seeker_v7_pipeline_state_t;

typedef struct {
    bool valid;
    float center_x_px;
    float center_y_px;
    uint32_t timestamp_us;
} seeker_v7_observation_t;

typedef struct {
    bool valid;
    float center_x_px;
    float center_y_px;
    float width_px;
    float height_px;
    float score;
} seeker_v7_detection_t;

typedef struct {
    mp_obj_base_t base;
    mp_obj_t model_obj;
    mp_obj_t workspace_obj;
    py_ml_model_obj_t *model;
    uint8_t *workspace;
    size_t workspace_bytes;
    seeker_v7_scale_t scales[SEEKER_V7_MAX_SCALES];
    seeker_v7_config_t config;
    uint8_t scale_count;
    uint8_t verify_candidates;
    uint16_t source_size_px;
    uint16_t verify_radius_px;
    uint8_t confirm_hits;
    uint8_t confirm_window;
    uint16_t confirm_radius_px;
    uint8_t track_miss_max;
    uint8_t track_min_frames;
    float lead_frames;
    int8_t output_threshold;
    int8_t output_zero_point;
    float output_scale;
    uint16_t output_columns;
    int8_t track_output_threshold;
    bool grid;
    seeker_v7_pipeline_state_t state;
    uint8_t misses;
    uint16_t dwell_frames;
    bool cue_valid;
    bool cue_velocity_valid;
    float cue_x_px;
    float cue_y_px;
    float cue_velocity_x_px_frame;
    float cue_velocity_y_px_frame;
    seeker_v7_observation_t observations[SEEKER_V7_PIPELINE_MAX_CONFIRM_FRAMES];
    uint8_t observation_count;
    uint8_t observation_next;
} py_seeker_v7_pipeline_obj_t;

static void pipeline_dict_store(mp_obj_t dict, qstr key, mp_obj_t value) {
    mp_obj_dict_store(dict, MP_OBJ_NEW_QSTR(key), value);
}

static uint16_t pipeline_u16(mp_int_t value, mp_rom_error_text_t message) {
    if ((value < 0) || (value > UINT16_MAX)) {
        mp_raise_ValueError(message);
    }
    return (uint16_t) value;
}

static uint8_t pipeline_u8(mp_int_t value, mp_rom_error_text_t message) {
    if ((value < 0) || (value > UINT8_MAX)) {
        mp_raise_ValueError(message);
    }
    return (uint8_t) value;
}

static uint8_t pipeline_parse_scales(mp_obj_t scales_obj, seeker_v7_scale_t *scales) {
    size_t scale_count;
    mp_obj_t *scale_items;

    mp_obj_get_array(scales_obj, &scale_count, &scale_items);
    if ((scale_count == 0u) || (scale_count > SEEKER_V7_MAX_SCALES)) {
        mp_raise_ValueError(MP_ERROR_TEXT("scales must contain 1 to 4 pairs"));
    }
    for (size_t scale_index = 0u; scale_index < scale_count; ++scale_index) {
        mp_obj_t *diameters;

        mp_obj_get_array_fixed_n(scale_items[scale_index], 2, &diameters);
        scales[scale_index].core_diameter_px = pipeline_u16(
            mp_obj_get_int(diameters[0]), MP_ERROR_TEXT("core diameter out of range"));
        scales[scale_index].surround_diameter_px = pipeline_u16(
            mp_obj_get_int(diameters[1]), MP_ERROR_TEXT("surround diameter out of range"));
    }
    return (uint8_t) scale_count;
}

static size_t pipeline_shape_item(mp_obj_tuple_t *shapes, size_t tensor_index,
                                  size_t axis) {
    mp_obj_tuple_t *shape = MP_OBJ_TO_PTR(shapes->items[tensor_index]);

    if (axis >= shape->len) {
        mp_raise_ValueError(MP_ERROR_TEXT("model tensor shape is invalid"));
    }
    return (size_t) mp_obj_get_int(shape->items[axis]);
}

static void pipeline_reset_state(py_seeker_v7_pipeline_obj_t *self,
                                 seeker_v7_pipeline_state_t state) {
    self->state = state;
    self->misses = 0u;
    self->dwell_frames = 0u;
    self->cue_valid = false;
    self->cue_velocity_valid = false;
    self->cue_x_px = 400.0f;
    self->cue_y_px = 400.0f;
    self->cue_velocity_x_px_frame = 0.0f;
    self->cue_velocity_y_px_frame = 0.0f;
    self->observation_count = 0u;
    self->observation_next = 0u;
    memset(self->observations, 0, sizeof(self->observations));
}

static const char *pipeline_state_name(seeker_v7_pipeline_state_t state) {
    switch (state) {
        case SEEKER_V7_PIPELINE_ACQUIRE:
            return "ACQUIRE";
        case SEEKER_V7_PIPELINE_TRACK:
            return "TRACK";
        case SEEKER_V7_PIPELINE_REACQUIRE:
            return "REACQUIRE";
        default:
            return "INVALID";
    }
}

static seeker_v7_pipeline_state_t pipeline_parse_state(mp_obj_t state_obj) {
    const char *state = mp_obj_str_get_str(state_obj);

    if (strcmp(state, "ACQUIRE") == 0) {
        return SEEKER_V7_PIPELINE_ACQUIRE;
    }
    if (strcmp(state, "TRACK") == 0) {
        return SEEKER_V7_PIPELINE_TRACK;
    }
    if (strcmp(state, "REACQUIRE") == 0) {
        return SEEKER_V7_PIPELINE_REACQUIRE;
    }
    mp_raise_ValueError(MP_ERROR_TEXT("state must be ACQUIRE, TRACK, or REACQUIRE"));
}

static void pipeline_clamp_roi(float center_x_px, float center_y_px,
                               uint16_t side_px, uint16_t field_width_px,
                               uint16_t field_height_px, rectangle_t *roi) {
    int x_px = (int) lroundf(center_x_px - side_px * 0.5f);
    int y_px = (int) lroundf(center_y_px - side_px * 0.5f);
    int maximum_x_px = field_width_px - side_px;
    int maximum_y_px = field_height_px - side_px;

    if (x_px < 0) {
        x_px = 0;
    } else if (x_px > maximum_x_px) {
        x_px = maximum_x_px;
    }
    if (y_px < 0) {
        y_px = 0;
    } else if (y_px > maximum_y_px) {
        y_px = maximum_y_px;
    }
    roi->x = x_px;
    roi->y = y_px;
    roi->w = side_px;
    roi->h = side_px;
}

static void pipeline_xor_tensor(uint8_t *tensor, size_t tensor_bytes) {
    for (size_t index = 0u; index < tensor_bytes; ++index) {
        tensor[index] ^= 0x80u;
    }
}

static void pipeline_copy_model_input(py_seeker_v7_pipeline_obj_t *self,
                                      image_t *image, const rectangle_t *roi) {
    uint8_t *tensor = ml_backend_get_input(self->model, 0u);

    if (self->source_size_px == SEEKER_V7_PIPELINE_MODEL_SIZE_PX) {
        size_t stride_bytes = image_line_size(image);

        for (uint16_t y_px = 0u; y_px < SEEKER_V7_PIPELINE_MODEL_SIZE_PX; ++y_px) {
            memcpy(tensor + (size_t) y_px * SEEKER_V7_PIPELINE_MODEL_SIZE_PX,
                   image->data + (size_t) (roi->y + y_px) * stride_bytes + roi->x,
                   SEEKER_V7_PIPELINE_MODEL_SIZE_PX);
        }
    } else {
        image_t destination = {
            .w = SEEKER_V7_PIPELINE_MODEL_SIZE_PX,
            .h = SEEKER_V7_PIPELINE_MODEL_SIZE_PX,
            .pixfmt = PIXFORMAT_GRAYSCALE,
            .data = tensor,
        };
        rectangle_t source_roi = *roi;
        imlib_draw_image(&destination, image, 0, 0, 1.0f, 1.0f, &source_roi,
                         -1, 255, NULL, NULL,
                         IMAGE_HINT_BILINEAR | IMAGE_HINT_CENTER
                         | IMAGE_HINT_SCALE_ASPECT_IGNORE
                         | IMAGE_HINT_BLACK_BACKGROUND,
                         NULL, NULL, NULL, NULL);
    }
    pipeline_xor_tensor(tensor,
                        SEEKER_V7_PIPELINE_MODEL_SIZE_PX
                        * SEEKER_V7_PIPELINE_MODEL_SIZE_PX);
}

static seeker_v7_detection_t pipeline_run_model(
    py_seeker_v7_pipeline_obj_t *self, image_t *image, const rectangle_t *roi,
    int8_t output_threshold, uint32_t *copy_cycles, uint32_t *verify_cycles) {
    uint32_t started_cycles = omv_cycles_now();
    seeker_v7_detection_t detection = {0};

    pipeline_copy_model_input(self, image, roi);
    *copy_cycles += omv_cycles_now() - started_cycles;
    started_cycles = omv_cycles_now();
    if (ml_backend_run_inference(self->model) != 0) {
        mp_raise_msg(&mp_type_RuntimeError, MP_ERROR_TEXT("model inference failed"));
    }
    int8_t *output = ml_backend_get_output(self->model, 0u);
    *verify_cycles += omv_cycles_now() - started_cycles;

    int best_score = output_threshold;
    size_t best_column = self->output_columns;
    for (size_t column = 0u; column < self->output_columns; ++column) {
        int score = output[4u * self->output_columns + column];

        if (score > best_score) {
            best_score = score;
            best_column = column;
        }
    }
    if (best_column == self->output_columns) {
        return detection;
    }

    float center_x = (output[best_column] - self->output_zero_point)
        * self->output_scale;
    float center_y = (output[self->output_columns + best_column]
                      - self->output_zero_point) * self->output_scale;
    float width = (output[2u * self->output_columns + best_column]
                   - self->output_zero_point) * self->output_scale;
    float height = (output[3u * self->output_columns + best_column]
                    - self->output_zero_point) * self->output_scale;

    if ((width <= 0.0f) || (height <= 0.0f)) {
        return detection;
    }
    detection.valid = true;
    detection.center_x_px = roi->x + center_x * self->source_size_px;
    detection.center_y_px = roi->y + center_y * self->source_size_px;
    detection.width_px = width * self->source_size_px;
    detection.height_px = height * self->source_size_px;
    detection.score = (best_score - self->output_zero_point) * self->output_scale;
    return detection;
}

static void pipeline_update_cue(py_seeker_v7_pipeline_obj_t *self,
                                const seeker_v7_detection_t *detection) {
    if (self->cue_valid) {
        self->cue_velocity_x_px_frame = detection->center_x_px - self->cue_x_px;
        self->cue_velocity_y_px_frame = detection->center_y_px - self->cue_y_px;
        self->cue_velocity_valid = true;
    }
    self->cue_x_px = detection->center_x_px;
    self->cue_y_px = detection->center_y_px;
    self->cue_valid = true;
}

static bool pipeline_confirm(py_seeker_v7_pipeline_obj_t *self,
                             const seeker_v7_detection_t *detection,
                             uint32_t timestamp_us, float velocity_x_px_s,
                             float velocity_y_px_s) {
    seeker_v7_observation_t *slot = &self->observations[self->observation_next];

    slot->valid = detection->valid;
    slot->center_x_px = detection->center_x_px;
    slot->center_y_px = detection->center_y_px;
    slot->timestamp_us = timestamp_us;
    self->observation_next = (uint8_t) ((self->observation_next + 1u)
                                        % self->confirm_window);
    if (self->observation_count < self->confirm_window) {
        ++self->observation_count;
    }
    if (!detection->valid) {
        return false;
    }

    uint8_t consistent_hits = 0u;
    uint32_t radius_squared_px2 = (uint32_t) self->confirm_radius_px
        * self->confirm_radius_px;
    for (uint8_t index = 0u; index < self->observation_count; ++index) {
        const seeker_v7_observation_t *observation = &self->observations[index];

        if (!observation->valid) {
            continue;
        }
        float elapsed_s = (int32_t) (timestamp_us - observation->timestamp_us)
            * 1.0e-6f;
        float delta_x_px = observation->center_x_px
            + velocity_x_px_s * elapsed_s - detection->center_x_px;
        float delta_y_px = observation->center_y_px
            + velocity_y_px_s * elapsed_s - detection->center_y_px;
        if (delta_x_px * delta_x_px + delta_y_px * delta_y_px
            <= radius_squared_px2) {
            ++consistent_hits;
        }
    }
    if (consistent_hits < self->confirm_hits) {
        return false;
    }
    self->observation_count = 0u;
    self->observation_next = 0u;
    memset(self->observations, 0, sizeof(self->observations));
    return true;
}

static mp_obj_t pipeline_detection_obj(const seeker_v7_detection_t *detection) {
    if (!detection->valid) {
        return mp_const_none;
    }
    mp_obj_t fields[] = {
        mp_obj_new_float(detection->center_x_px),
        mp_obj_new_float(detection->center_y_px),
        mp_obj_new_float(detection->width_px),
        mp_obj_new_float(detection->height_px),
        mp_obj_new_float(detection->score),
    };
    return mp_obj_new_tuple(MP_ARRAY_SIZE(fields), fields);
}

static mp_obj_t pipeline_candidates_obj(const seeker_v7_candidate_t *candidates,
                                        uint8_t candidate_count,
                                        const rectangle_t *scan_roi) {
    mp_obj_t result = mp_obj_new_list(0u, NULL);

    for (uint8_t index = 0u; index < candidate_count; ++index) {
        mp_obj_t fields[] = {
            mp_obj_new_int_from_uint(candidates[index].x_px + scan_roi->x),
            mp_obj_new_int_from_uint(candidates[index].y_px + scan_roi->y),
            mp_obj_new_int_from_uint(candidates[index].scale_index),
            mp_obj_new_int_from_uint(candidates[index].score_z2_q8),
            mp_obj_new_int(candidates[index].contrast_q8),
        };
        mp_obj_list_append(result,
                           mp_obj_new_tuple(MP_ARRAY_SIZE(fields), fields));
    }
    return result;
}

// Process one grayscale frame and return native pipeline state, detections, and timings.
static mp_obj_t pipeline_process(size_t n_args, const mp_obj_t *pos_args,
                                 mp_map_t *kwargs) {
    enum {
        ARG_roi,
        ARG_timestamp_us,
        ARG_hint_velocity_x_px_s,
        ARG_hint_velocity_y_px_s,
    };
    static const mp_arg_t allowed_args[] = {
        { MP_QSTR_roi, MP_ARG_KW_ONLY | MP_ARG_OBJ, {.u_rom_obj = MP_ROM_NONE} },
        { MP_QSTR_timestamp_us, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 0} },
        { MP_QSTR_hint_velocity_x_px_s, MP_ARG_KW_ONLY | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_hint_velocity_y_px_s, MP_ARG_KW_ONLY | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
    };
    mp_arg_val_t args[MP_ARRAY_SIZE(allowed_args)];
    py_seeker_v7_pipeline_obj_t *self = MP_OBJ_TO_PTR(pos_args[0]);
    image_t *image = py_helper_arg_to_image(
        pos_args[1], ARG_IMAGE_UNCOMPRESSED | ARG_IMAGE_GRAYSCALE);

    mp_arg_parse_all(n_args - 2u, pos_args + 2u, kwargs,
                     MP_ARRAY_SIZE(allowed_args), allowed_args, args);
    if ((image->w < self->source_size_px) || (image->h < self->source_size_px)
        || (image->w > UINT16_MAX) || (image->h > UINT16_MAX)) {
        mp_raise_ValueError(MP_ERROR_TEXT("image does not fit the model source crop"));
    }
    float velocity_x_px_s = args[ARG_hint_velocity_x_px_s].u_obj == MP_OBJ_NULL
        ? 0.0f : mp_obj_get_float(args[ARG_hint_velocity_x_px_s].u_obj);
    float velocity_y_px_s = args[ARG_hint_velocity_y_px_s].u_obj == MP_OBJ_NULL
        ? 0.0f : mp_obj_get_float(args[ARG_hint_velocity_y_px_s].u_obj);
    uint32_t timestamp_us = (uint32_t) args[ARG_timestamp_us].u_int;
    rectangle_t scan_roi = { .x = 0, .y = 0, .w = image->w, .h = image->h };
    rectangle_t model_roi = {0};
    seeker_v7_candidate_t candidates[SEEKER_V7_MAX_CANDIDATES] = {0};
    seeker_v7_metrics_t metrics = {0};
    seeker_v7_detection_t raw_detection = {0};
    seeker_v7_detection_t reported_detection = {0};
    uint8_t npu_calls = 0u;
    uint8_t selected_candidate = UINT8_MAX;
    uint32_t proposal_cycles = 0u;
    uint32_t copy_cycles = 0u;
    uint32_t verify_cycles = 0u;
    uint32_t started_cycles = omv_cycles_now();

    if ((self->state != SEEKER_V7_PIPELINE_TRACK)
        && (args[ARG_roi].u_obj != mp_const_none)) {
        scan_roi = py_helper_arg_to_roi(args[ARG_roi].u_obj, image);
    }

    if (self->state == SEEKER_V7_PIPELINE_TRACK) {
        float center_x_px = self->cue_valid ? self->cue_x_px : image->w * 0.5f;
        float center_y_px = self->cue_valid ? self->cue_y_px : image->h * 0.5f;
        if (self->cue_velocity_valid) {
            center_x_px += self->lead_frames * self->cue_velocity_x_px_frame;
            center_y_px += self->lead_frames * self->cue_velocity_y_px_frame;
        }
        pipeline_clamp_roi(center_x_px, center_y_px, self->source_size_px,
                           image->w, image->h, &model_roi);
        raw_detection = pipeline_run_model(
            self, image, &model_roi, self->track_output_threshold,
            &copy_cycles, &verify_cycles);
        npu_calls = 1u;
        reported_detection = raw_detection;
        ++self->dwell_frames;
        if (raw_detection.valid) {
            self->misses = 0u;
            pipeline_update_cue(self, &raw_detection);
        } else {
            ++self->misses;
            if ((self->misses >= self->track_miss_max)
                && (self->dwell_frames >= self->track_min_frames)) {
                pipeline_reset_state(self, SEEKER_V7_PIPELINE_REACQUIRE);
            }
        }
    } else {
        uint32_t proposal_started_cycles = omv_cycles_now();
        size_t stride_bytes = image_line_size(image);
        seeker_v7_status_t status = self->grid
            ? seeker_v7_grid_scan(
                image->data + (size_t) scan_roi.y * stride_bytes + scan_roi.x,
                scan_roi.w, scan_roi.h, stride_bytes, self->scales,
                self->scale_count, &self->config, self->workspace,
                self->workspace_bytes, candidates, SEEKER_V7_MAX_CANDIDATES,
                &metrics)
            : seeker_v7_proposal_scan(
                image->data + (size_t) scan_roi.y * stride_bytes + scan_roi.x,
                scan_roi.w, scan_roi.h, stride_bytes, self->scales,
                self->scale_count, &self->config, self->workspace,
                self->workspace_bytes, candidates, SEEKER_V7_MAX_CANDIDATES,
                &metrics);
        proposal_cycles = omv_cycles_now() - proposal_started_cycles;
        if (status == SEEKER_V7_INVALID_ARGUMENT) {
            mp_raise_ValueError(MP_ERROR_TEXT("invalid scan ROI for pipeline configuration"));
        }
        if (status == SEEKER_V7_WORKSPACE_TOO_SMALL) {
            mp_raise_ValueError(MP_ERROR_TEXT("pipeline workspace is too small"));
        }
        if (status != SEEKER_V7_OK) {
            mp_raise_msg(&mp_type_RuntimeError, MP_ERROR_TEXT("proposal scan failed"));
        }
        uint8_t verify_count = metrics.candidate_count < self->verify_candidates
            ? metrics.candidate_count : self->verify_candidates;
        uint32_t verify_radius_squared_px2 = (uint32_t) self->verify_radius_px
            * self->verify_radius_px;
        for (uint8_t candidate_index = 0u; candidate_index < verify_count;
             ++candidate_index) {
            float proposal_x_px = candidates[candidate_index].x_px + scan_roi.x;
            float proposal_y_px = candidates[candidate_index].y_px + scan_roi.y;
            pipeline_clamp_roi(proposal_x_px, proposal_y_px,
                               self->source_size_px, image->w, image->h,
                               &model_roi);
            raw_detection = pipeline_run_model(
                self, image, &model_roi, self->output_threshold,
                &copy_cycles, &verify_cycles);
            ++npu_calls;
            selected_candidate = candidate_index;
            if (raw_detection.valid) {
                float delta_x_px = raw_detection.center_x_px - proposal_x_px;
                float delta_y_px = raw_detection.center_y_px - proposal_y_px;
                if (delta_x_px * delta_x_px + delta_y_px * delta_y_px
                    <= verify_radius_squared_px2) {
                    break;
                }
                raw_detection.valid = false;
            }
        }
        bool confirmed = pipeline_confirm(
            self, &raw_detection, timestamp_us, velocity_x_px_s,
            velocity_y_px_s);
        if (confirmed) {
            reported_detection = raw_detection;
            pipeline_reset_state(self, SEEKER_V7_PIPELINE_TRACK);
            pipeline_update_cue(self, &reported_detection);
        }
    }
    uint32_t total_cycles = omv_cycles_now() - started_cycles;

    mp_obj_t result = mp_obj_new_dict(16u);
    pipeline_dict_store(result, MP_QSTR_state,
                        mp_obj_new_str(pipeline_state_name(self->state),
                                       strlen(pipeline_state_name(self->state))));
    pipeline_dict_store(result, MP_QSTR_target,
                        pipeline_detection_obj(&reported_detection));
    pipeline_dict_store(result, MP_QSTR_raw_target,
                        pipeline_detection_obj(&raw_detection));
    pipeline_dict_store(result, MP_QSTR_candidates,
                        pipeline_candidates_obj(candidates,
                                                metrics.candidate_count,
                                                &scan_roi));
    mp_obj_t roi_fields[] = {
        mp_obj_new_int(model_roi.x), mp_obj_new_int(model_roi.y),
        mp_obj_new_int(model_roi.w), mp_obj_new_int(model_roi.h),
    };
    pipeline_dict_store(result, MP_QSTR_model_roi,
                        mp_obj_new_tuple(MP_ARRAY_SIZE(roi_fields), roi_fields));
    pipeline_dict_store(result, MP_QSTR_candidate_count,
                        mp_obj_new_int_from_uint(metrics.candidate_count));
    pipeline_dict_store(result, MP_QSTR_selected_candidate,
                        mp_obj_new_int_from_uint(selected_candidate));
    pipeline_dict_store(result, MP_QSTR_npu_calls,
                        mp_obj_new_int_from_uint(npu_calls));
    pipeline_dict_store(result, MP_QSTR_proposal_us,
                        mp_obj_new_int_from_uint(omv_cycles_to_us(proposal_cycles)));
    pipeline_dict_store(result, MP_QSTR_copy_us,
                        mp_obj_new_int_from_uint(omv_cycles_to_us(copy_cycles)));
    pipeline_dict_store(result, MP_QSTR_verify_us,
                        mp_obj_new_int_from_uint(omv_cycles_to_us(verify_cycles)));
    pipeline_dict_store(result, MP_QSTR_total_us,
                        mp_obj_new_int_from_uint(omv_cycles_to_us(total_cycles)));
    pipeline_dict_store(result, MP_QSTR_threshold_hits,
                        mp_obj_new_int_from_uint(metrics.threshold_hits));
    pipeline_dict_store(result, MP_QSTR_exact_scores_evaluated,
                        mp_obj_new_int_from_uint(metrics.exact_scores_evaluated));
    pipeline_dict_store(result, MP_QSTR_source_bytes_read,
                        mp_obj_new_int_from_ull(metrics.source_bytes_read));
    return result;
}
static MP_DEFINE_CONST_FUN_OBJ_KW(pipeline_process_obj, 2u, pipeline_process);

// Reset the native state machine to ACQUIRE, TRACK, or REACQUIRE.
static mp_obj_t pipeline_reset(size_t n_args, const mp_obj_t *args) {
    py_seeker_v7_pipeline_obj_t *self = MP_OBJ_TO_PTR(args[0]);
    seeker_v7_pipeline_state_t state = n_args == 1u
        ? SEEKER_V7_PIPELINE_ACQUIRE : pipeline_parse_state(args[1]);

    pipeline_reset_state(self, state);
    return mp_const_none;
}
static MP_DEFINE_CONST_FUN_OBJ_VAR_BETWEEN(pipeline_reset_obj, 1u, 2u,
                                           pipeline_reset);

// Create a native seeker pipeline; model must be an int8 160x160 grayscale YoloV8 export.
static mp_obj_t pipeline_make_new(const mp_obj_type_t *type, size_t n_args,
                                  size_t n_kw, const mp_obj_t *all_args) {
    enum {
        ARG_model,
        ARG_workspace,
        ARG_scales,
        ARG_grid,
        ARG_area_size_px,
        ARG_cell_size_px,
        ARG_nms_radius_px,
        ARG_noise_variance_px2,
        ARG_min_score_z2_q8,
        ARG_max_candidates,
        ARG_verify_candidates,
        ARG_source_size_px,
        ARG_threshold,
        ARG_thresholds,
        ARG_verify_radius_px,
        ARG_confirm_hits,
        ARG_confirm_window,
        ARG_confirm_radius_px,
        ARG_track_miss_max,
        ARG_track_min_frames,
        ARG_lead_frames,
    };
    static const mp_arg_t allowed_args[] = {
        { MP_QSTR_model, MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_workspace, MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_scales, MP_ARG_REQUIRED | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_grid, MP_ARG_KW_ONLY | MP_ARG_BOOL, {.u_bool = false} },
        { MP_QSTR_area_size_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 8} },
        { MP_QSTR_cell_size_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 16} },
        { MP_QSTR_nms_radius_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 16} },
        { MP_QSTR_noise_variance_px2, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 16} },
        { MP_QSTR_min_score_z2_q8, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 4 << SEEKER_V7_SCORE_Q_BITS} },
        { MP_QSTR_max_candidates, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 8} },
        { MP_QSTR_verify_candidates, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 4} },
        { MP_QSTR_source_size_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 160} },
        { MP_QSTR_threshold, MP_ARG_KW_ONLY | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_thresholds, MP_ARG_KW_ONLY | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
        { MP_QSTR_verify_radius_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 48} },
        { MP_QSTR_confirm_hits, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 2} },
        { MP_QSTR_confirm_window, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 3} },
        { MP_QSTR_confirm_radius_px, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 32} },
        { MP_QSTR_track_miss_max, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 4} },
        { MP_QSTR_track_min_frames, MP_ARG_KW_ONLY | MP_ARG_INT, {.u_int = 3} },
        { MP_QSTR_lead_frames, MP_ARG_KW_ONLY | MP_ARG_OBJ, {.u_obj = MP_OBJ_NULL} },
    };
    mp_arg_val_t args[MP_ARRAY_SIZE(allowed_args)];

    mp_arg_parse_all_kw_array(n_args, n_kw, all_args,
                              MP_ARRAY_SIZE(allowed_args), allowed_args, args);
    py_seeker_v7_pipeline_obj_t *self = mp_obj_malloc(
        py_seeker_v7_pipeline_obj_t, type);
    self->model_obj = args[ARG_model].u_obj;
    self->workspace_obj = args[ARG_workspace].u_obj;
    self->model = MP_OBJ_TO_PTR(self->model_obj);
    mp_buffer_info_t workspace;
    mp_get_buffer_raise(self->workspace_obj, &workspace, MP_BUFFER_WRITE);
    self->workspace = workspace.buf;
    self->workspace_bytes = workspace.len;
    self->scale_count = pipeline_parse_scales(args[ARG_scales].u_obj,
                                               self->scales);
    self->config = (seeker_v7_config_t) {
        .area_size_px = pipeline_u16(args[ARG_area_size_px].u_int,
                                     MP_ERROR_TEXT("area size out of range")),
        .cell_size_px = pipeline_u16(args[ARG_cell_size_px].u_int,
                                     MP_ERROR_TEXT("cell size out of range")),
        .nms_radius_px = pipeline_u16(args[ARG_nms_radius_px].u_int,
                                      MP_ERROR_TEXT("NMS radius out of range")),
        .noise_variance_px2 = pipeline_u16(args[ARG_noise_variance_px2].u_int,
                                           MP_ERROR_TEXT("noise variance out of range")),
        .min_score_z2_q8 = pipeline_u16(args[ARG_min_score_z2_q8].u_int,
                                        MP_ERROR_TEXT("minimum score out of range")),
        .max_candidates = pipeline_u8(args[ARG_max_candidates].u_int,
                                      MP_ERROR_TEXT("candidate count out of range")),
    };
    self->verify_candidates = pipeline_u8(args[ARG_verify_candidates].u_int,
                                           MP_ERROR_TEXT("verify count out of range"));
    self->source_size_px = pipeline_u16(args[ARG_source_size_px].u_int,
                                        MP_ERROR_TEXT("source size out of range"));
    self->verify_radius_px = pipeline_u16(args[ARG_verify_radius_px].u_int,
                                          MP_ERROR_TEXT("verify radius out of range"));
    self->confirm_hits = pipeline_u8(args[ARG_confirm_hits].u_int,
                                     MP_ERROR_TEXT("confirm hits out of range"));
    self->confirm_window = pipeline_u8(args[ARG_confirm_window].u_int,
                                       MP_ERROR_TEXT("confirm window out of range"));
    self->confirm_radius_px = pipeline_u16(args[ARG_confirm_radius_px].u_int,
                                           MP_ERROR_TEXT("confirm radius out of range"));
    self->track_miss_max = pipeline_u8(args[ARG_track_miss_max].u_int,
                                       MP_ERROR_TEXT("miss count out of range"));
    self->track_min_frames = pipeline_u8(args[ARG_track_min_frames].u_int,
                                         MP_ERROR_TEXT("track dwell out of range"));
    self->lead_frames = args[ARG_lead_frames].u_obj == MP_OBJ_NULL
        ? 1.0f : mp_obj_get_float(args[ARG_lead_frames].u_obj);
    self->grid = args[ARG_grid].u_bool;

    if ((self->verify_candidates == 0u)
        || (self->verify_candidates > self->config.max_candidates)
        || (self->source_size_px != 80u
            && self->source_size_px != 160u
            && self->source_size_px != 192u
            && self->source_size_px != 384u)
        || (self->confirm_hits == 0u)
        || (self->confirm_hits > self->confirm_window)
        || (self->confirm_window > SEEKER_V7_PIPELINE_MAX_CONFIRM_FRAMES)
        || (self->track_miss_max == 0u)) {
        mp_raise_ValueError(MP_ERROR_TEXT("invalid pipeline configuration"));
    }
    if ((self->model->inputs_size != 1u) || (self->model->outputs_size != 1u)
        || (pipeline_shape_item(self->model->input_shape, 0u, 0u) != 1u)
        || (pipeline_shape_item(self->model->input_shape, 0u, 1u) != 160u)
        || (pipeline_shape_item(self->model->input_shape, 0u, 2u) != 160u)
        || (pipeline_shape_item(self->model->input_shape, 0u, 3u) != 1u)
        || (pipeline_shape_item(self->model->output_shape, 0u, 0u) != 1u)
        || (pipeline_shape_item(self->model->output_shape, 0u, 1u)
            != SEEKER_V7_PIPELINE_YOLO_FIELDS)
        || (mp_obj_get_int(self->model->input_dtype->items[0]) != 'b')
        || (mp_obj_get_int(self->model->output_dtype->items[0]) != 'b')) {
        mp_raise_ValueError(MP_ERROR_TEXT("model is not an int8 160x160 one-class YoloV8 export"));
    }
    self->output_columns = pipeline_u16(
        pipeline_shape_item(self->model->output_shape, 0u, 2u),
        MP_ERROR_TEXT("model output is too wide"));
    self->output_scale = mp_obj_get_float(self->model->output_scale->items[0]);
    self->output_zero_point = (int8_t) mp_obj_get_int(
        self->model->output_zero_point->items[0]);
    float threshold = args[ARG_threshold].u_obj == MP_OBJ_NULL
        ? 0.45f : mp_obj_get_float(args[ARG_threshold].u_obj);
    float track_threshold = threshold;
    if (args[ARG_thresholds].u_obj != MP_OBJ_NULL) {
        mp_obj_t *threshold_items;

        mp_obj_get_array_fixed_n(args[ARG_thresholds].u_obj, 2,
                                 &threshold_items);
        threshold = mp_obj_get_float(threshold_items[0]);
        track_threshold = mp_obj_get_float(threshold_items[1]);
    }
    int threshold_raw = (int) floorf(threshold / self->output_scale)
        + self->output_zero_point;
    if ((threshold <= 0.0f) || (threshold >= 1.0f)
        || (threshold_raw < INT8_MIN) || (threshold_raw > INT8_MAX)) {
        mp_raise_ValueError(MP_ERROR_TEXT("threshold is outside the model quantization range"));
    }
    self->output_threshold = (int8_t) threshold_raw;
    int track_threshold_raw = (int) floorf(track_threshold / self->output_scale)
        + self->output_zero_point;
    if ((track_threshold <= 0.0f) || (track_threshold >= 1.0f)
        || (track_threshold_raw < INT8_MIN)
        || (track_threshold_raw > INT8_MAX)) {
        mp_raise_ValueError(MP_ERROR_TEXT("track threshold is outside the model quantization range"));
    }
    self->track_output_threshold = (int8_t) track_threshold_raw;

    size_t required_workspace_bytes = self->grid
        ? seeker_v7_grid_workspace_bytes(
            800u, 800u, self->scales, self->scale_count, &self->config)
        : seeker_v7_proposal_workspace_bytes(
            800u, 800u, self->scales, self->scale_count, &self->config);
    if ((required_workspace_bytes == 0u)
        || (self->workspace_bytes < required_workspace_bytes)) {
        mp_raise_ValueError(MP_ERROR_TEXT("workspace does not fit an 800x800 scan"));
    }
    pipeline_reset_state(self, SEEKER_V7_PIPELINE_ACQUIRE);
    return MP_OBJ_FROM_PTR(self);
}

static const mp_rom_map_elem_t pipeline_locals_dict_table[] = {
    { MP_ROM_QSTR(MP_QSTR_process), MP_ROM_PTR(&pipeline_process_obj) },
    { MP_ROM_QSTR(MP_QSTR_reset), MP_ROM_PTR(&pipeline_reset_obj) },
};
static MP_DEFINE_CONST_DICT(pipeline_locals_dict, pipeline_locals_dict_table);

MP_DEFINE_CONST_OBJ_TYPE(
    py_seeker_v7_pipeline_type,
    MP_QSTR_Pipeline,
    MP_TYPE_FLAG_NONE,
    make_new, pipeline_make_new,
    locals_dict, &pipeline_locals_dict
    );
