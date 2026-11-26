#include "seeker_v7_proposal.h"

#include <limits.h>
#include <stdbool.h>
#include <string.h>

#if defined(SEEKER_V7_PROFILE_CYCLES)
#include "omv_cycles.h"
#endif

#define SEEKER_V7_ALIGNMENT 8u
#define SEEKER_V7_MAX_SCORE_Z2_Q8 (32u << SEEKER_V7_SCORE_Q_BITS)
#define SEEKER_V7_POLARITIES 2u
#define SEEKER_V7_SPARSE_NOISE_WEIGHT 1224u

typedef struct {
    uint8_t *cursor;
    size_t remaining_bytes;
} workspace_cursor_t;

typedef struct {
    uint16_t minimum_x_px;
    uint16_t minimum_y_px;
    uint16_t maximum_x_px;
    uint16_t maximum_y_px;
    uint8_t minimum_value;
    uint8_t maximum_value;
    uint8_t minimum_tied;
    uint8_t maximum_tied;
} cell_extrema_t;

typedef struct {
    uint16_t x_px;
    uint16_t y_px;
    uint16_t cheap_score;
    uint8_t core_diameter_px;
    uint8_t scale_index;
    int8_t polarity;
} sparse_candidate_t;

typedef struct {
    seeker_v7_candidate_t *cell_peaks;
    cell_extrema_t *cell_extrema;
    sparse_candidate_t *sparse_candidates;
    size_t cell_count;
    size_t sparse_candidate_count;
    size_t payload_bytes;
    uint16_t cell_columns;
    uint16_t cell_rows;
} workspace_layout_t;

static uint32_t profile_cycles_now(void)
{
#if defined(SEEKER_V7_PROFILE_CYCLES)
    return omv_cycles_now();
#else
    return 0u;
#endif
}

static void profile_cycles_finish(uint32_t *total_cycles, uint32_t started_cycles)
{
#if defined(SEEKER_V7_PROFILE_CYCLES)
    *total_cycles += omv_cycles_now() - started_cycles;
#else
    (void)total_cycles;
    (void)started_cycles;
#endif
}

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
        if (!valid_scale(&scales[scale_index])
            || (scales[scale_index].surround_diameter_px > width_px)
            || (scales[scale_index].surround_diameter_px > height_px)) {
            return false;
        }
    }

    layout->cell_columns = (uint16_t)(
        ((uint32_t)width_px + config->cell_size_px - 1u) / config->cell_size_px);
    layout->cell_rows = (uint16_t)(
        ((uint32_t)height_px + config->cell_size_px - 1u) / config->cell_size_px);
    if (!size_multiply(layout->cell_columns, layout->cell_rows,
                       &layout->cell_count)
        || !size_multiply(layout->cell_count, SEEKER_V7_POLARITIES,
                          &layout->sparse_candidate_count)
        || !aligned_size_add(&total_bytes, layout->cell_count,
                             sizeof(seeker_v7_candidate_t))
        || !aligned_size_add(&total_bytes, layout->cell_count,
                             sizeof(cell_extrema_t))
        || !aligned_size_add(&total_bytes, layout->sparse_candidate_count,
                             sizeof(sparse_candidate_t))) {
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
    workspace_layout_t *layout)
{
    workspace_cursor_t cursor = {
        .cursor = (uint8_t *)workspace,
        .remaining_bytes = workspace_bytes,
    };

    layout->cell_peaks = (seeker_v7_candidate_t *)take_workspace(
        &cursor, layout->cell_count, sizeof(seeker_v7_candidate_t));
    layout->cell_extrema = (cell_extrema_t *)take_workspace(
        &cursor, layout->cell_count, sizeof(cell_extrema_t));
    layout->sparse_candidates = (sparse_candidate_t *)take_workspace(
        &cursor, layout->sparse_candidate_count, sizeof(sparse_candidate_t));
    return (layout->cell_peaks != NULL)
        && (layout->cell_extrema != NULL)
        && (layout->sparse_candidates != NULL);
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

static void find_cell_extrema(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    const seeker_v7_config_t *config,
    workspace_layout_t *layout,
    seeker_v7_metrics_t *metrics)
{
    uint16_t cell_y;

    for (cell_y = 0u; cell_y < layout->cell_rows; ++cell_y) {
        uint16_t start_y_px = (uint16_t)(cell_y * config->cell_size_px);
        uint16_t end_y_px = (uint16_t)(
            (uint32_t)start_y_px + config->cell_size_px < height_px
                ? start_y_px + config->cell_size_px : height_px);
        uint16_t cell_x;

        for (cell_x = 0u; cell_x < layout->cell_columns; ++cell_x) {
            uint16_t start_x_px = (uint16_t)(cell_x * config->cell_size_px);
            uint16_t end_x_px = (uint16_t)(
                (uint32_t)start_x_px + config->cell_size_px < width_px
                    ? start_x_px + config->cell_size_px : width_px);
            uint8_t first_value = image[
                (size_t)start_y_px * stride_bytes + start_x_px];
            cell_extrema_t extrema = {
                .minimum_x_px = start_x_px,
                .minimum_y_px = start_y_px,
                .maximum_x_px = start_x_px,
                .maximum_y_px = start_y_px,
                .minimum_value = first_value,
                .maximum_value = first_value,
                .minimum_tied = 0u,
                .maximum_tied = 0u,
            };
            uint16_t y_px;

            for (y_px = start_y_px; y_px < end_y_px; ++y_px) {
                const uint8_t *row = image + (size_t)y_px * stride_bytes;
                uint16_t x_px = start_x_px;

                if (y_px == start_y_px) {
                    ++x_px;
                }
                for (; x_px < end_x_px; ++x_px) {
                    uint8_t value = row[x_px];

                    if (value < extrema.minimum_value) {
                        extrema.minimum_x_px = x_px;
                        extrema.minimum_y_px = y_px;
                        extrema.minimum_tied = 0u;
                        extrema.minimum_value = value;
                    } else if (value == extrema.minimum_value) {
                        extrema.minimum_tied = 1u;
                    }
                    if (value > extrema.maximum_value) {
                        extrema.maximum_x_px = x_px;
                        extrema.maximum_y_px = y_px;
                        extrema.maximum_tied = 0u;
                        extrema.maximum_value = value;
                    } else if (value == extrema.maximum_value) {
                        extrema.maximum_tied = 1u;
                    }
                }
            }
            layout->cell_extrema[
                (size_t)cell_y * layout->cell_columns + cell_x] = extrema;
        }
    }
    metrics->pixels_evaluated = (uint32_t)width_px * height_px;
    metrics->source_bytes_read += (uint32_t)width_px * height_px;
}

static void refine_equal_region(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    uint16_t seed_x_px,
    uint16_t seed_y_px,
    uint16_t radius_px,
    uint8_t value,
    uint16_t *center_x_px,
    uint16_t *center_y_px,
    seeker_v7_metrics_t *metrics)
{
    uint16_t start_x_px = seed_x_px > radius_px
        ? (uint16_t)(seed_x_px - radius_px) : 0u;
    uint16_t start_y_px = seed_y_px > radius_px
        ? (uint16_t)(seed_y_px - radius_px) : 0u;
    uint16_t end_x_px = (uint16_t)(
        (uint32_t)seed_x_px + radius_px < width_px
            ? seed_x_px + radius_px : width_px - 1u);
    uint16_t end_y_px = (uint16_t)(
        (uint32_t)seed_y_px + radius_px < height_px
            ? seed_y_px + radius_px : height_px - 1u);
    uint32_t x_sum_px = 0u;
    uint32_t y_sum_px = 0u;
    uint16_t count = 0u;
    uint16_t y_px;

    for (y_px = start_y_px; y_px <= end_y_px; ++y_px) {
        const uint8_t *row = image + (size_t)y_px * stride_bytes;
        uint16_t x_px;

        for (x_px = start_x_px; x_px <= end_x_px; ++x_px) {
            if (row[x_px] == value) {
                x_sum_px += x_px;
                y_sum_px += y_px;
                ++count;
            }
            ++metrics->source_bytes_read;
        }
    }
    *center_x_px = (uint16_t)((x_sum_px + count / 2u) / count);
    *center_y_px = (uint16_t)((y_sum_px + count / 2u) / count);
}

static bool sparse_delta(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    uint16_t x_px,
    uint16_t y_px,
    uint16_t core_radius_px,
    uint16_t surround_radius_px,
    int32_t *delta,
    seeker_v7_metrics_t *metrics)
{
    const uint8_t *core_top;
    const uint8_t *middle;
    const uint8_t *core_bottom;
    const uint8_t *surround_top;
    const uint8_t *surround_bottom;
    uint32_t core_sum;
    uint32_t surround_sum;

    if ((x_px < surround_radius_px) || (y_px < surround_radius_px)
        || ((uint32_t)x_px + surround_radius_px >= width_px)
        || ((uint32_t)y_px + surround_radius_px >= height_px)) {
        return false;
    }
    middle = image + (size_t)y_px * stride_bytes;
    core_top = image + (size_t)(y_px - core_radius_px) * stride_bytes;
    core_bottom = image + (size_t)(y_px + core_radius_px) * stride_bytes;
    surround_top = image
        + (size_t)(y_px - surround_radius_px) * stride_bytes;
    surround_bottom = image
        + (size_t)(y_px + surround_radius_px) * stride_bytes;
    core_sum = (uint32_t)middle[x_px]
        + core_top[x_px - core_radius_px] + core_top[x_px]
        + core_top[x_px + core_radius_px] + middle[x_px - core_radius_px]
        + middle[x_px + core_radius_px]
        + core_bottom[x_px - core_radius_px] + core_bottom[x_px]
        + core_bottom[x_px + core_radius_px];
    surround_sum = (uint32_t)surround_top[x_px - surround_radius_px]
        + surround_top[x_px] + surround_top[x_px + surround_radius_px]
        + middle[x_px - surround_radius_px]
        + middle[x_px + surround_radius_px]
        + surround_bottom[x_px - surround_radius_px]
        + surround_bottom[x_px]
        + surround_bottom[x_px + surround_radius_px];
    *delta = (int32_t)core_sum * 8 - (int32_t)surround_sum * 9;
    metrics->source_bytes_read += 17u;
    return true;
}

static void update_sparse_candidate(
    sparse_candidate_t *candidate,
    uint16_t x_px,
    uint16_t y_px,
    uint8_t core_diameter_px,
    uint8_t scale_index,
    int8_t polarity,
    int32_t signed_delta)
{
    uint32_t score = (uint32_t)(polarity > 0 ? signed_delta : -signed_delta);

    if (((score > candidate->cheap_score)
         || ((score == candidate->cheap_score)
             && (core_diameter_px > candidate->core_diameter_px)))
        && (score <= UINT16_MAX)) {
        candidate->x_px = x_px;
        candidate->y_px = y_px;
        candidate->cheap_score = (uint16_t)score;
        candidate->core_diameter_px = core_diameter_px;
        candidate->scale_index = scale_index;
        candidate->polarity = polarity;
    }
}

static void rank_sparse_candidates(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    workspace_layout_t *layout,
    seeker_v7_metrics_t *metrics)
{
    size_t cell_index;

    for (cell_index = 0u; cell_index < layout->cell_count; ++cell_index) {
        const cell_extrema_t *extrema = &layout->cell_extrema[cell_index];
        sparse_candidate_t *bright = layout->sparse_candidates
            + cell_index * SEEKER_V7_POLARITIES;
        sparse_candidate_t *dark = bright + 1u;
        uint8_t scale_index;

        if (extrema->minimum_value == extrema->maximum_value) {
            continue;
        }
        for (scale_index = 0u; scale_index < scale_count; ++scale_index) {
            uint16_t bright_x_px = extrema->maximum_x_px;
            uint16_t bright_y_px = extrema->maximum_y_px;
            uint16_t dark_x_px = extrema->minimum_x_px;
            uint16_t dark_y_px = extrema->minimum_y_px;
            uint16_t refine_radius_px = (uint16_t)(
                scales[scale_index].core_diameter_px - 1u);
            uint16_t core_radius_px = (uint16_t)(
                scales[scale_index].core_diameter_px / 2u);
            uint16_t surround_radius_px = (uint16_t)(
                scales[scale_index].surround_diameter_px / 2u);
            int32_t signed_delta;

            if (extrema->maximum_tied != 0u) {
                refine_equal_region(
                    image, width_px, height_px, stride_bytes,
                    bright_x_px, bright_y_px, refine_radius_px,
                    extrema->maximum_value,
                    &bright_x_px, &bright_y_px, metrics);
            }
            if (extrema->minimum_tied != 0u) {
                refine_equal_region(
                    image, width_px, height_px, stride_bytes,
                    dark_x_px, dark_y_px, refine_radius_px,
                    extrema->minimum_value,
                    &dark_x_px, &dark_y_px, metrics);
            }
            if (sparse_delta(image, width_px, height_px, stride_bytes,
                             bright_x_px, bright_y_px,
                             core_radius_px, surround_radius_px,
                             &signed_delta, metrics)
                && (signed_delta > 0)) {
                update_sparse_candidate(
                    bright, bright_x_px, bright_y_px,
                    (uint8_t)scales[scale_index].core_diameter_px,
                    scale_index, 1, signed_delta);
            }
            if (sparse_delta(image, width_px, height_px, stride_bytes,
                             dark_x_px, dark_y_px,
                             core_radius_px, surround_radius_px,
                             &signed_delta, metrics)
                && (signed_delta < 0)) {
                update_sparse_candidate(
                    dark, dark_x_px, dark_y_px,
                    (uint8_t)scales[scale_index].core_diameter_px,
                    scale_index, -1, signed_delta);
            }
        }
    }
}

static void window_moments(
    const uint8_t *image,
    size_t stride_bytes,
    uint16_t center_x_px,
    uint16_t center_y_px,
    uint16_t radius_px,
    uint32_t *sum,
    uint32_t *square_sum,
    seeker_v7_metrics_t *metrics)
{
    uint16_t y_px;

    *sum = 0u;
    *square_sum = 0u;
    for (y_px = (uint16_t)(center_y_px - radius_px);
         y_px <= (uint16_t)(center_y_px + radius_px); ++y_px) {
        const uint8_t *row = image + (size_t)y_px * stride_bytes;
        uint16_t x_px;

        for (x_px = (uint16_t)(center_x_px - radius_px);
             x_px <= (uint16_t)(center_x_px + radius_px); ++x_px) {
            uint32_t value = row[x_px];
            *sum += value;
            *square_sum += value * value;
            ++metrics->source_bytes_read;
        }
    }
}

static bool exact_candidate(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    const seeker_v7_scale_t *scale,
    uint8_t scale_index,
    const seeker_v7_config_t *config,
    const sparse_candidate_t *sparse,
    seeker_v7_candidate_t *candidate,
    seeker_v7_metrics_t *metrics)
{
    uint16_t core_radius_px = (uint16_t)(scale->core_diameter_px / 2u);
    uint16_t surround_radius_px = (uint16_t)(
        scale->surround_diameter_px / 2u);
    uint32_t core_sum;
    uint32_t core_square_sum;
    uint32_t outer_sum;
    uint32_t outer_square_sum;
    uint32_t core_count;
    uint32_t surround_count;
    uint32_t ring_count;
    uint32_t ring_sum;
    uint32_t ring_square_sum;
    int64_t signed_delta;
    uint64_t delta;
    uint64_t variance_numerator;
    uint64_t variance_floor;
    uint64_t denominator;
    uint64_t score_numerator;
    uint64_t score_z2_q8;

    if ((sparse->cheap_score == 0u)
        || (sparse->x_px < surround_radius_px)
        || (sparse->y_px < surround_radius_px)
        || ((uint32_t)sparse->x_px + surround_radius_px >= width_px)
        || ((uint32_t)sparse->y_px + surround_radius_px >= height_px)) {
        return false;
    }
    window_moments(image, stride_bytes, sparse->x_px, sparse->y_px,
                   surround_radius_px, &outer_sum, &outer_square_sum, metrics);
    window_moments(image, stride_bytes, sparse->x_px, sparse->y_px,
                   core_radius_px, &core_sum, &core_square_sum, metrics);
    core_count = (uint32_t)scale->core_diameter_px * scale->core_diameter_px;
    surround_count
        = (uint32_t)scale->surround_diameter_px * scale->surround_diameter_px;
    ring_count = surround_count - core_count;
    ring_sum = outer_sum - core_sum;
    ring_square_sum = outer_square_sum - core_square_sum;
    signed_delta = (int64_t)core_sum * ring_count
        - (int64_t)ring_sum * core_count;
    if (((signed_delta >= 0) ? 1 : -1) != sparse->polarity) {
        return false;
    }
    delta = (uint64_t)(signed_delta < 0 ? -signed_delta : signed_delta);
    variance_numerator
        = (uint64_t)ring_square_sum * ring_count - square_u64(ring_sum);
    variance_floor = (uint64_t)ring_count * ring_count
        * config->noise_variance_px2;
    if (variance_numerator < variance_floor) {
        variance_numerator = variance_floor;
    }
    denominator = (uint64_t)core_count * core_count * variance_numerator;
    score_numerator = square_u64(delta) << SEEKER_V7_SCORE_Q_BITS;
    if (score_numerator
        < (uint64_t)config->min_score_z2_q8 * denominator) {
        return false;
    }

    score_z2_q8 = score_numerator / denominator;
    candidate->x_px = sparse->x_px;
    candidate->y_px = sparse->y_px;
    candidate->scale_index = scale_index;
    candidate->polarity = sparse->polarity;
    candidate->score_z2_q8 = (uint32_t)(
        score_z2_q8 > UINT32_MAX ? UINT32_MAX : score_z2_q8);
    candidate->contrast_q8 = (int32_t)(
        signed_delta * (1 << SEEKER_V7_SCORE_Q_BITS)
        / (int64_t)((uint64_t)core_count * ring_count));
    return true;
}

static void score_sparse_candidates(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    const seeker_v7_scale_t *scales,
    const seeker_v7_config_t *config,
    workspace_layout_t *layout,
    seeker_v7_metrics_t *metrics)
{
    size_t sparse_index;

    for (sparse_index = 0u;
         sparse_index < layout->sparse_candidate_count; ++sparse_index) {
        const sparse_candidate_t *sparse
            = &layout->sparse_candidates[sparse_index];
        size_t cell_index = sparse_index / SEEKER_V7_POLARITIES;
        seeker_v7_candidate_t candidate;

        if (sparse->cheap_score == 0u) {
            continue;
        }
        ++metrics->provisional_peaks;
        if ((square_u64(sparse->cheap_score) << SEEKER_V7_SCORE_Q_BITS)
            < (uint64_t)config->min_score_z2_q8
                * SEEKER_V7_SPARSE_NOISE_WEIGHT
                * config->noise_variance_px2) {
            continue;
        }
        ++metrics->exact_scores_evaluated;
        if (!exact_candidate(image, width_px, height_px, stride_bytes,
                             &scales[sparse->scale_index],
                             sparse->scale_index, config, sparse,
                             &candidate, metrics)) {
            continue;
        }
        ++metrics->threshold_hits;
        if ((layout->cell_peaks[cell_index].score_z2_q8 == 0u)
            || candidate_is_better(&candidate,
                                   &layout->cell_peaks[cell_index])) {
            layout->cell_peaks[cell_index] = candidate;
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

static void select_candidates(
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
        seeker_v7_candidate_t *best = NULL;

        for (cell_index = 0u; cell_index < layout->cell_count; ++cell_index) {
            seeker_v7_candidate_t *candidate = &layout->cell_peaks[cell_index];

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
        best->score_z2_q8 = 0u;
    }
    metrics->candidate_count = selected_count;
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
    uint32_t started_cycles;

    if ((image == NULL) || (workspace == NULL) || (candidates == NULL)
        || (metrics == NULL) || (stride_bytes < width_px)
        || (candidate_capacity == 0u)
        || !describe_workspace(width_px, height_px, scales, scale_count,
                               config, &layout)) {
        return SEEKER_V7_INVALID_ARGUMENT;
    }
    required_bytes = layout.payload_bytes + (SEEKER_V7_ALIGNMENT - 1u);
    if ((workspace_bytes < required_bytes)
        || !assign_workspace(workspace, workspace_bytes, &layout)) {
        return SEEKER_V7_WORKSPACE_TOO_SMALL;
    }

    memset(metrics, 0, sizeof(*metrics));
    started_cycles = profile_cycles_now();
    memset(candidates, 0, (size_t)candidate_capacity * sizeof(*candidates));
    memset(layout.cell_peaks, 0,
           layout.cell_count * sizeof(*layout.cell_peaks));
    memset(layout.cell_extrema, 0,
           layout.cell_count * sizeof(*layout.cell_extrema));
    memset(layout.sparse_candidates, 0,
           layout.sparse_candidate_count * sizeof(*layout.sparse_candidates));
    profile_cycles_finish(&metrics->setup_cycles, started_cycles);
    metrics->workspace_peak_bytes = (uint32_t)required_bytes;

    started_cycles = profile_cycles_now();
    find_cell_extrema(image, width_px, height_px, stride_bytes,
                      config, &layout, metrics);
    profile_cycles_finish(&metrics->extrema_cycles, started_cycles);
    started_cycles = profile_cycles_now();
    rank_sparse_candidates(image, width_px, height_px, stride_bytes,
                           scales, scale_count, &layout, metrics);
    profile_cycles_finish(&metrics->sparse_cycles, started_cycles);
    started_cycles = profile_cycles_now();
    score_sparse_candidates(image, width_px, height_px, stride_bytes,
                            scales, config, &layout, metrics);
    profile_cycles_finish(&metrics->exact_cycles, started_cycles);
    started_cycles = profile_cycles_now();
    select_candidates(&layout, config, candidates,
                      candidate_capacity, metrics);
    profile_cycles_finish(&metrics->nms_cycles, started_cycles);
    return SEEKER_V7_OK;
}
