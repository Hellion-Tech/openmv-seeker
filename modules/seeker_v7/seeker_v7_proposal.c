#include "seeker_v7_proposal.h"

#include <limits.h>
#include <stdbool.h>
#include <string.h>

#if defined(__ARM_FEATURE_MVE)
#include <arm_mve.h>
#endif

#define SEEKER_V7_ALIGNMENT 8u
#define SEEKER_V7_MAX_SCORE_Z2_Q8 (32u << SEEKER_V7_SCORE_Q_BITS)

typedef struct {
    uint8_t *cursor;
    size_t remaining_bytes;
} workspace_cursor_t;

typedef struct {
    seeker_v7_candidate_t *cell_peaks;
    uint32_t *outer_row_sums;
    uint32_t *outer_row_square_sums;
    uint32_t *core_row_sums;
    uint32_t *core_row_square_sums;
    uint32_t *core_delay_sums;
    uint32_t *core_delay_square_sums;
    uint32_t *outer_vertical_sums;
    uint32_t *outer_vertical_square_sums;
    uint32_t *core_vertical_sums;
    uint32_t *core_vertical_square_sums;
    uint32_t *row_prefix_sums;
    uint32_t *row_prefix_square_sums;
    size_t cell_count;
    size_t payload_bytes;
    uint16_t cell_columns;
    uint16_t cell_rows;
    uint16_t maximum_core_diameter_px;
    uint16_t maximum_surround_diameter_px;
    uint16_t maximum_delay_rows;
} workspace_layout_t;

static bool size_add(size_t left, size_t right, size_t *result)
{
    if (left > SIZE_MAX - right) {
        return false;
    }
    *result = left + right;
    return true;
}

static bool size_multiply(size_t left, size_t right, size_t *result)
{
    if ((left != 0u) && (right > SIZE_MAX / left)) {
        return false;
    }
    *result = left * right;
    return true;
}

static bool aligned_size_add(size_t *total_bytes, size_t item_count, size_t item_bytes)
{
    size_t bytes;
    size_t aligned_total;

    if (!size_multiply(item_count, item_bytes, &bytes)) {
        return false;
    }
    aligned_total = (*total_bytes + (SEEKER_V7_ALIGNMENT - 1u))
        & ~(size_t)(SEEKER_V7_ALIGNMENT - 1u);
    if (aligned_total < *total_bytes) {
        return false;
    }
    return size_add(aligned_total, bytes, total_bytes);
}

static bool valid_scale(const seeker_v7_scale_t *scale)
{
    return (scale->core_diameter_px >= 1u)
        && ((scale->core_diameter_px & 1u) != 0u)
        && (scale->surround_diameter_px > scale->core_diameter_px)
        && ((scale->surround_diameter_px & 1u) != 0u)
        && (scale->surround_diameter_px <= SEEKER_V7_MAX_DIAMETER_PX);
}

static bool describe_workspace(
    uint16_t width_px,
    uint16_t height_px,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config,
    workspace_layout_t *layout)
{
    size_t total_bytes = 0u;
    size_t row_items;
    uint8_t scale_index;

    if ((width_px == 0u) || (height_px == 0u) || (scales == NULL)
        || (config == NULL) || (layout == NULL) || (scale_count == 0u)
        || (scale_count > SEEKER_V7_MAX_SCALES)
        || (config->cell_size_px == 0u) || (config->noise_variance_px2 == 0u)
        || (config->min_score_z2_q8 == 0u)
        || (config->min_score_z2_q8 > SEEKER_V7_MAX_SCORE_Z2_Q8)
        || (config->max_candidates == 0u)
        || (config->max_candidates > SEEKER_V7_MAX_CANDIDATES)) {
        return false;
    }

    memset(layout, 0, sizeof(*layout));
    for (scale_index = 0u; scale_index < scale_count; ++scale_index) {
        uint16_t delay_rows;
        if (!valid_scale(&scales[scale_index])) {
            return false;
        }
        if (scales[scale_index].surround_diameter_px > width_px
            || scales[scale_index].surround_diameter_px > height_px) {
            return false;
        }
        if (scales[scale_index].core_diameter_px
            > layout->maximum_core_diameter_px) {
            layout->maximum_core_diameter_px = scales[scale_index].core_diameter_px;
        }
        if (scales[scale_index].surround_diameter_px
            > layout->maximum_surround_diameter_px) {
            layout->maximum_surround_diameter_px
                = scales[scale_index].surround_diameter_px;
        }
        delay_rows = (uint16_t)(
            (scales[scale_index].surround_diameter_px
             - scales[scale_index].core_diameter_px) / 2u + 1u);
        if (delay_rows > layout->maximum_delay_rows) {
            layout->maximum_delay_rows = delay_rows;
        }
    }

    layout->cell_columns = (uint16_t)(
        ((uint32_t)width_px + config->cell_size_px - 1u) / config->cell_size_px);
    layout->cell_rows = (uint16_t)(
        ((uint32_t)height_px + config->cell_size_px - 1u) / config->cell_size_px);
    if (!size_multiply(layout->cell_columns, layout->cell_rows,
                       &layout->cell_count)) {
        return false;
    }
    if (!aligned_size_add(&total_bytes, layout->cell_count,
                          sizeof(seeker_v7_candidate_t))) {
        return false;
    }

    if (!size_multiply(layout->maximum_surround_diameter_px, width_px,
                       &row_items)
        || !aligned_size_add(&total_bytes, row_items, sizeof(uint32_t))
        || !aligned_size_add(&total_bytes, row_items, sizeof(uint32_t))) {
        return false;
    }
    if (!size_multiply(layout->maximum_core_diameter_px, width_px, &row_items)
        || !aligned_size_add(&total_bytes, row_items, sizeof(uint32_t))
        || !aligned_size_add(&total_bytes, row_items, sizeof(uint32_t))) {
        return false;
    }
    if (!size_multiply(layout->maximum_delay_rows, width_px, &row_items)
        || !aligned_size_add(&total_bytes, row_items, sizeof(uint32_t))
        || !aligned_size_add(&total_bytes, row_items, sizeof(uint32_t))) {
        return false;
    }
    for (scale_index = 0u; scale_index < 4u; ++scale_index) {
        if (!aligned_size_add(&total_bytes, width_px, sizeof(uint32_t))) {
            return false;
        }
    }
    if (!aligned_size_add(&total_bytes, (size_t)width_px + 1u, sizeof(uint32_t))
        || !aligned_size_add(&total_bytes, (size_t)width_px + 1u,
                             sizeof(uint32_t))) {
        return false;
    }
    if (total_bytes > UINT32_MAX - (SEEKER_V7_ALIGNMENT - 1u)) {
        return false;
    }
    layout->payload_bytes = total_bytes;
    return true;
}

static void *take_workspace(
    workspace_cursor_t *cursor,
    size_t item_count,
    size_t item_bytes)
{
    uintptr_t address = (uintptr_t)cursor->cursor;
    uintptr_t aligned_address = (address + (SEEKER_V7_ALIGNMENT - 1u))
        & ~(uintptr_t)(SEEKER_V7_ALIGNMENT - 1u);
    size_t padding = (size_t)(aligned_address - address);
    size_t bytes;

    if (!size_multiply(item_count, item_bytes, &bytes)
        || (padding > cursor->remaining_bytes)
        || (bytes > cursor->remaining_bytes - padding)) {
        return NULL;
    }
    cursor->cursor += padding + bytes;
    cursor->remaining_bytes -= padding + bytes;
    return (void *)aligned_address;
}

static bool assign_workspace(
    void *workspace,
    size_t workspace_bytes,
    uint16_t width_px,
    workspace_layout_t *layout)
{
    workspace_cursor_t cursor;
    size_t row_items;

    cursor.cursor = (uint8_t *)workspace;
    cursor.remaining_bytes = workspace_bytes;
    layout->cell_peaks = (seeker_v7_candidate_t *)take_workspace(
        &cursor, layout->cell_count, sizeof(seeker_v7_candidate_t));
    row_items = (size_t)layout->maximum_surround_diameter_px * width_px;
    layout->outer_row_sums = (uint32_t *)take_workspace(
        &cursor, row_items, sizeof(uint32_t));
    layout->outer_row_square_sums = (uint32_t *)take_workspace(
        &cursor, row_items, sizeof(uint32_t));
    row_items = (size_t)layout->maximum_core_diameter_px * width_px;
    layout->core_row_sums = (uint32_t *)take_workspace(
        &cursor, row_items, sizeof(uint32_t));
    layout->core_row_square_sums = (uint32_t *)take_workspace(
        &cursor, row_items, sizeof(uint32_t));
    row_items = (size_t)layout->maximum_delay_rows * width_px;
    layout->core_delay_sums = (uint32_t *)take_workspace(
        &cursor, row_items, sizeof(uint32_t));
    layout->core_delay_square_sums = (uint32_t *)take_workspace(
        &cursor, row_items, sizeof(uint32_t));
    layout->outer_vertical_sums = (uint32_t *)take_workspace(
        &cursor, width_px, sizeof(uint32_t));
    layout->outer_vertical_square_sums = (uint32_t *)take_workspace(
        &cursor, width_px, sizeof(uint32_t));
    layout->core_vertical_sums = (uint32_t *)take_workspace(
        &cursor, width_px, sizeof(uint32_t));
    layout->core_vertical_square_sums = (uint32_t *)take_workspace(
        &cursor, width_px, sizeof(uint32_t));
    layout->row_prefix_sums = (uint32_t *)take_workspace(
        &cursor, (size_t)width_px + 1u, sizeof(uint32_t));
    layout->row_prefix_square_sums = (uint32_t *)take_workspace(
        &cursor, (size_t)width_px + 1u, sizeof(uint32_t));

    return (layout->cell_peaks != NULL)
        && (layout->outer_row_sums != NULL)
        && (layout->outer_row_square_sums != NULL)
        && (layout->core_row_sums != NULL)
        && (layout->core_row_square_sums != NULL)
        && (layout->core_delay_sums != NULL)
        && (layout->core_delay_square_sums != NULL)
        && (layout->outer_vertical_sums != NULL)
        && (layout->outer_vertical_square_sums != NULL)
        && (layout->core_vertical_sums != NULL)
        && (layout->core_vertical_square_sums != NULL)
        && (layout->row_prefix_sums != NULL)
        && (layout->row_prefix_square_sums != NULL);
}

static void build_row_prefix(
    const uint8_t *row,
    uint16_t width_px,
    uint32_t *prefix_sums,
    uint32_t *prefix_square_sums)
{
    uint16_t x_px;

    prefix_sums[0] = 0u;
    prefix_square_sums[0] = 0u;
    for (x_px = 0u; x_px < width_px; ++x_px) {
        uint32_t pixel = row[x_px];
        prefix_sums[x_px + 1u] = prefix_sums[x_px] + pixel;
        prefix_square_sums[x_px + 1u]
            = prefix_square_sums[x_px] + pixel * pixel;
    }
}

static void horizontal_box_from_prefix(
    const uint32_t *prefix_sums,
    const uint32_t *prefix_square_sums,
    uint16_t width_px,
    uint16_t diameter_px,
    uint32_t *sums,
    uint32_t *square_sums)
{
    const uint16_t radius_px = (uint16_t)(diameter_px / 2u);
    uint16_t center_px = radius_px;
    const uint16_t end_px = (uint16_t)(width_px - radius_px);

    memset(sums, 0, (size_t)width_px * sizeof(*sums));
    memset(square_sums, 0, (size_t)width_px * sizeof(*square_sums));
#if defined(__ARM_FEATURE_MVE)
    for (; (uint32_t)center_px + 4u <= end_px;
         center_px = (uint16_t)(center_px + 4u)) {
        uint16_t left_px = (uint16_t)(center_px - radius_px);
        uint16_t right_px = (uint16_t)(center_px + radius_px + 1u);
        vst1q_u32(sums + center_px,
                  vsubq_u32(vld1q_u32(prefix_sums + right_px),
                            vld1q_u32(prefix_sums + left_px)));
        vst1q_u32(square_sums + center_px,
                  vsubq_u32(vld1q_u32(prefix_square_sums + right_px),
                            vld1q_u32(prefix_square_sums + left_px)));
    }
#endif
    for (; center_px < end_px; ++center_px) {
        uint16_t left_px = (uint16_t)(center_px - radius_px);
        uint16_t right_px = (uint16_t)(center_px + radius_px + 1u);
        sums[center_px] = prefix_sums[right_px] - prefix_sums[left_px];
        square_sums[center_px]
            = prefix_square_sums[right_px] - prefix_square_sums[left_px];
    }
}

static void update_vertical_sums(
    uint32_t *vertical_sums,
    uint32_t *vertical_square_sums,
    uint32_t *row_sums,
    uint32_t *row_square_sums,
    const uint32_t *prefix_sums,
    const uint32_t *prefix_square_sums,
    uint16_t width_px,
    uint16_t diameter_px,
    uint16_t row_index)
{
    size_t row_offset = (size_t)(row_index % diameter_px) * width_px;
    uint32_t *slot_sums = row_sums + row_offset;
    uint32_t *slot_square_sums = row_square_sums + row_offset;
    uint16_t x_px = 0u;

#if defined(__ARM_FEATURE_MVE)
    for (; (uint32_t)x_px + 4u <= width_px; x_px = (uint16_t)(x_px + 4u)) {
        uint32x4_t vertical = vld1q_u32(vertical_sums + x_px);
        uint32x4_t vertical_square = vld1q_u32(vertical_square_sums + x_px);
        vst1q_u32(vertical_sums + x_px,
                  vsubq_u32(vertical, vld1q_u32(slot_sums + x_px)));
        vst1q_u32(vertical_square_sums + x_px,
                  vsubq_u32(vertical_square,
                            vld1q_u32(slot_square_sums + x_px)));
    }
#endif
    for (; x_px < width_px; ++x_px) {
        vertical_sums[x_px] -= slot_sums[x_px];
        vertical_square_sums[x_px] -= slot_square_sums[x_px];
    }
    horizontal_box_from_prefix(prefix_sums, prefix_square_sums,
                               width_px, diameter_px,
                               slot_sums, slot_square_sums);
    x_px = 0u;
#if defined(__ARM_FEATURE_MVE)
    for (; (uint32_t)x_px + 4u <= width_px; x_px = (uint16_t)(x_px + 4u)) {
        uint32x4_t vertical = vld1q_u32(vertical_sums + x_px);
        uint32x4_t vertical_square = vld1q_u32(vertical_square_sums + x_px);
        vst1q_u32(vertical_sums + x_px,
                  vaddq_u32(vertical, vld1q_u32(slot_sums + x_px)));
        vst1q_u32(vertical_square_sums + x_px,
                  vaddq_u32(vertical_square,
                            vld1q_u32(slot_square_sums + x_px)));
    }
#endif
    for (; x_px < width_px; ++x_px) {
        vertical_sums[x_px] += slot_sums[x_px];
        vertical_square_sums[x_px] += slot_square_sums[x_px];
    }
}

static uint64_t square_u64(uint64_t value)
{
    return value * value;
}

static bool candidate_is_better(
    const seeker_v7_candidate_t *candidate,
    const seeker_v7_candidate_t *current)
{
    uint32_t candidate_contrast = (uint32_t)(
        candidate->contrast_q8 < 0 ? -candidate->contrast_q8
                                   : candidate->contrast_q8);
    uint32_t current_contrast = (uint32_t)(
        current->contrast_q8 < 0 ? -current->contrast_q8
                                 : current->contrast_q8);

    if (candidate->score_z2_q8 != current->score_z2_q8) {
        return candidate->score_z2_q8 > current->score_z2_q8;
    }
    if (candidate_contrast != current_contrast) {
        return candidate_contrast > current_contrast;
    }
    if (candidate->y_px != current->y_px) {
        return candidate->y_px < current->y_px;
    }
    return candidate->x_px < current->x_px;
}

static void score_scale(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    const seeker_v7_scale_t *scale,
    uint8_t scale_index,
    const seeker_v7_config_t *config,
    workspace_layout_t *layout,
    seeker_v7_metrics_t *metrics)
{
    const uint16_t core_diameter_px = scale->core_diameter_px;
    const uint16_t surround_diameter_px = scale->surround_diameter_px;
    const uint16_t core_radius_px = (uint16_t)(core_diameter_px / 2u);
    const uint16_t surround_radius_px = (uint16_t)(surround_diameter_px / 2u);
    const uint16_t delay_rows = (uint16_t)(
        surround_radius_px - core_radius_px + 1u);
    const uint32_t core_count = (uint32_t)core_diameter_px * core_diameter_px;
    const uint32_t surround_count
        = (uint32_t)surround_diameter_px * surround_diameter_px;
    const uint32_t ring_count = surround_count - core_count;
    const uint64_t variance_floor = (uint64_t)ring_count * ring_count
        * config->noise_variance_px2;
    size_t outer_rows = (size_t)surround_diameter_px * width_px;
    size_t core_rows = (size_t)core_diameter_px * width_px;
    size_t delayed_rows = (size_t)delay_rows * width_px;
    uint16_t y_px;

    memset(layout->outer_row_sums, 0, outer_rows * sizeof(uint32_t));
    memset(layout->outer_row_square_sums, 0, outer_rows * sizeof(uint32_t));
    memset(layout->core_row_sums, 0, core_rows * sizeof(uint32_t));
    memset(layout->core_row_square_sums, 0, core_rows * sizeof(uint32_t));
    memset(layout->core_delay_sums, 0, delayed_rows * sizeof(uint32_t));
    memset(layout->core_delay_square_sums, 0,
           delayed_rows * sizeof(uint32_t));
    memset(layout->outer_vertical_sums, 0,
           (size_t)width_px * sizeof(uint32_t));
    memset(layout->outer_vertical_square_sums, 0,
           (size_t)width_px * sizeof(uint32_t));
    memset(layout->core_vertical_sums, 0,
           (size_t)width_px * sizeof(uint32_t));
    memset(layout->core_vertical_square_sums, 0,
           (size_t)width_px * sizeof(uint32_t));

    for (y_px = 0u; y_px < height_px; ++y_px) {
        const uint8_t *source_row = image + (size_t)y_px * stride_bytes;

        build_row_prefix(source_row, width_px,
                         layout->row_prefix_sums,
                         layout->row_prefix_square_sums);
        update_vertical_sums(
            layout->outer_vertical_sums,
            layout->outer_vertical_square_sums,
            layout->outer_row_sums,
            layout->outer_row_square_sums,
            layout->row_prefix_sums,
            layout->row_prefix_square_sums,
            width_px,
            surround_diameter_px,
            y_px);
        update_vertical_sums(
            layout->core_vertical_sums,
            layout->core_vertical_square_sums,
            layout->core_row_sums,
            layout->core_row_square_sums,
            layout->row_prefix_sums,
            layout->row_prefix_square_sums,
            width_px,
            core_diameter_px,
            y_px);

        if ((uint32_t)y_px + 1u >= core_diameter_px) {
            uint16_t core_center_y_px = (uint16_t)(y_px - core_radius_px);
            size_t delay_offset = (size_t)(core_center_y_px % delay_rows)
                * width_px;
            memcpy(layout->core_delay_sums + delay_offset,
                   layout->core_vertical_sums,
                   (size_t)width_px * sizeof(uint32_t));
            memcpy(layout->core_delay_square_sums + delay_offset,
                   layout->core_vertical_square_sums,
                   (size_t)width_px * sizeof(uint32_t));
        }

        if ((uint32_t)y_px + 1u >= surround_diameter_px) {
            uint16_t center_y_px = (uint16_t)(y_px - surround_radius_px);
            size_t delay_offset = (size_t)(center_y_px % delay_rows) * width_px;
            const uint32_t *delayed_core_sums
                = layout->core_delay_sums + delay_offset;
            const uint32_t *delayed_core_square_sums
                = layout->core_delay_square_sums + delay_offset;
            uint16_t x_px;

            for (x_px = surround_radius_px;
                 x_px < (uint16_t)(width_px - surround_radius_px); ++x_px) {
                uint64_t core_sum = delayed_core_sums[x_px];
                uint64_t core_square_sum = delayed_core_square_sums[x_px];
                uint64_t ring_sum = layout->outer_vertical_sums[x_px] - core_sum;
                uint64_t ring_square_sum
                    = layout->outer_vertical_square_sums[x_px] - core_square_sum;
                int64_t signed_delta = (int64_t)(core_sum * ring_count)
                    - (int64_t)(ring_sum * core_count);
                uint64_t delta = (uint64_t)(
                    signed_delta < 0 ? -signed_delta : signed_delta);
                uint64_t variance_numerator
                    = ring_square_sum * ring_count - square_u64(ring_sum);
                uint64_t denominator;
                uint64_t score_numerator;

                ++metrics->pixels_evaluated;
                if (variance_numerator < variance_floor) {
                    variance_numerator = variance_floor;
                }
                denominator = (uint64_t)core_count * core_count
                    * variance_numerator;
                score_numerator = square_u64(delta) << SEEKER_V7_SCORE_Q_BITS;
                if (score_numerator
                    >= (uint64_t)config->min_score_z2_q8 * denominator) {
                    uint64_t score_z2_q8 = score_numerator / denominator;
                    uint16_t cell_x = (uint16_t)(x_px / config->cell_size_px);
                    uint16_t cell_y = (uint16_t)(
                        center_y_px / config->cell_size_px);
                    size_t cell_index = (size_t)cell_y * layout->cell_columns
                        + cell_x;
                    seeker_v7_candidate_t candidate;

                    candidate.x_px = x_px;
                    candidate.y_px = center_y_px;
                    candidate.scale_index = scale_index;
                    candidate.polarity = (int8_t)(signed_delta >= 0 ? 1 : -1);
                    candidate.score_z2_q8 = (uint32_t)(
                        score_z2_q8 > UINT32_MAX ? UINT32_MAX : score_z2_q8);
                    candidate.contrast_q8 = (int32_t)(
                        signed_delta * (1 << SEEKER_V7_SCORE_Q_BITS)
                        / (int64_t)((uint64_t)core_count * ring_count));
                    ++metrics->threshold_hits;
                    if ((layout->cell_peaks[cell_index].score_z2_q8 == 0u)
                        || candidate_is_better(
                            &candidate, &layout->cell_peaks[cell_index])) {
                        layout->cell_peaks[cell_index] = candidate;
                    }
                }
            }
        }
    }
}

static bool suppressed_by_selected(
    const seeker_v7_candidate_t *candidate,
    const seeker_v7_candidate_t *selected,
    uint8_t selected_count,
    uint16_t nms_radius_px)
{
    uint8_t selected_index;
    uint32_t radius_squared = (uint32_t)nms_radius_px * nms_radius_px;

    for (selected_index = 0u; selected_index < selected_count; ++selected_index) {
        int32_t dx_px = (int32_t)candidate->x_px - selected[selected_index].x_px;
        int32_t dy_px = (int32_t)candidate->y_px - selected[selected_index].y_px;
        uint64_t distance_squared = (uint64_t)((int64_t)dx_px * dx_px)
            + (uint64_t)((int64_t)dy_px * dy_px);
        if (distance_squared <= radius_squared) {
            return true;
        }
    }
    return false;
}

static uint8_t select_candidates(
    workspace_layout_t *layout,
    const seeker_v7_config_t *config,
    seeker_v7_candidate_t *candidates,
    uint8_t candidate_capacity,
    seeker_v7_metrics_t *metrics)
{
    uint8_t limit = config->max_candidates;
    uint8_t selected_count = 0u;
    size_t cell_index;

    if (limit > candidate_capacity) {
        limit = candidate_capacity;
    }
    for (cell_index = 0u; cell_index < layout->cell_count; ++cell_index) {
        if (layout->cell_peaks[cell_index].score_z2_q8 != 0u) {
            ++metrics->populated_cells;
        }
    }

    while (selected_count < limit) {
        const seeker_v7_candidate_t *best = NULL;
        for (cell_index = 0u; cell_index < layout->cell_count; ++cell_index) {
            const seeker_v7_candidate_t *candidate
                = &layout->cell_peaks[cell_index];
            if ((candidate->score_z2_q8 == 0u)
                || suppressed_by_selected(candidate, candidates, selected_count,
                                          config->nms_radius_px)) {
                continue;
            }
            if ((best == NULL) || candidate_is_better(candidate, best)) {
                best = candidate;
            }
        }
        if (best == NULL) {
            break;
        }
        candidates[selected_count++] = *best;
        ((seeker_v7_candidate_t *)best)->score_z2_q8 = 0u;
    }
    metrics->candidate_count = selected_count;
    return selected_count;
}

size_t seeker_v7_proposal_workspace_bytes(
    uint16_t width_px,
    uint16_t height_px,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config)
{
    workspace_layout_t layout;

    if (!describe_workspace(width_px, height_px, scales, scale_count,
                            config, &layout)) {
        return 0u;
    }
    return layout.payload_bytes + (SEEKER_V7_ALIGNMENT - 1u);
}

seeker_v7_status_t seeker_v7_proposal_scan(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config,
    void *workspace,
    size_t workspace_bytes,
    seeker_v7_candidate_t *candidates,
    uint8_t candidate_capacity,
    seeker_v7_metrics_t *metrics)
{
    workspace_layout_t layout;
    size_t required_bytes;
    uint8_t scale_index;

    if ((image == NULL) || (workspace == NULL) || (candidates == NULL)
        || (metrics == NULL) || (stride_bytes < width_px)
        || (candidate_capacity == 0u)
        || !describe_workspace(width_px, height_px, scales, scale_count,
                               config, &layout)) {
        return SEEKER_V7_INVALID_ARGUMENT;
    }
    required_bytes = layout.payload_bytes + (SEEKER_V7_ALIGNMENT - 1u);
    if ((workspace_bytes < required_bytes)
        || !assign_workspace(workspace, workspace_bytes, width_px, &layout)) {
        return SEEKER_V7_WORKSPACE_TOO_SMALL;
    }

    memset(metrics, 0, sizeof(*metrics));
    memset(candidates, 0, (size_t)candidate_capacity * sizeof(*candidates));
    memset(layout.cell_peaks, 0,
           layout.cell_count * sizeof(*layout.cell_peaks));
    metrics->workspace_peak_bytes = (uint32_t)required_bytes;
    metrics->source_bytes_read = (uint64_t)width_px * height_px * scale_count;

    for (scale_index = 0u; scale_index < scale_count; ++scale_index) {
        score_scale(image, width_px, height_px, stride_bytes,
                    &scales[scale_index], scale_index, config,
                    &layout, metrics);
    }
    (void)select_candidates(&layout, config, candidates,
                            candidate_capacity, metrics);
    return SEEKER_V7_OK;
}
