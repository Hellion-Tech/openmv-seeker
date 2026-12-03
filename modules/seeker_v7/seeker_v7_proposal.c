#include "seeker_v7_proposal.h"

#include <limits.h>
#include <stdbool.h>
#include <string.h>

#if defined(__ARM_FEATURE_MVE)
#include <arm_mve.h>
#endif

#if defined(SEEKER_V7_PROFILE_CYCLES)
#include "omv_cycles.h"
#endif

#define SEEKER_V7_ALIGNMENT 8u
#define SEEKER_V7_MIN_AREA_SIZE_PX 4u
#define SEEKER_V7_MAX_AREA_SIZE_PX 8u
#define SEEKER_V7_MAX_CELL_SIZE_PX 4096u
#define SEEKER_V7_MAX_SCORE_Z2_Q8 (32u << SEEKER_V7_SCORE_Q_BITS)
#define SEEKER_V7_SPARSE_NOISE_WEIGHT 1224u
#define SEEKER_V7_GRID_SHORTLIST 64u
#define SEEKER_V7_GRID_SCORE_BINS (SEEKER_V7_MAX_SCORE_Z2_Q8 + 1u)

typedef struct {
    uint8_t *cursor;
    size_t remaining_bytes;
} workspace_cursor_t;

typedef struct {
    uint16_t center_x_px;
    uint16_t center_y_px;
    uint16_t area_sum;
    uint16_t area_contrast_sum;
    uint16_t internal_darkness_sum;
    uint8_t valid;
} cell_dark_area_t;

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
    cell_dark_area_t *cell_dark_areas;
    sparse_candidate_t *sparse_candidates;
    size_t cell_count;
    size_t sparse_candidate_count;
    size_t payload_bytes;
    uint16_t cell_columns;
    uint16_t cell_rows;
} workspace_layout_t;

typedef struct {
    uint16_t support_or_score_q8;
    uint8_t mean;
    uint8_t center_x_offset_px;
    uint8_t center_y_offset_px;
} grid_block_t;

typedef struct {
    uint32_t sum;
    uint32_t internal_darkness_sum;
    uint8_t center_x_offset_px;
    uint8_t center_y_offset_px;
} grid_block_measurement_t;

typedef struct {
    uint32_t square_sum_5;
    uint32_t square_sum_3;
    uint16_t sum_5;
    uint16_t sum_3;
} grid_column_moments_t;

typedef struct {
    grid_block_t *blocks;
    grid_column_moments_t *column_moments;
    uint16_t *score_histogram;
    seeker_v7_candidate_t *exact_peaks;
    size_t block_count;
    size_t payload_bytes;
    uint16_t block_columns;
    uint16_t block_rows;
    uint8_t block_size_px;
    uint8_t exact_peak_count;
} grid_workspace_layout_t;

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

static bool valid_scales_and_config(
    uint16_t width_px,
    uint16_t height_px,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config)
{
    uint8_t scale_index;

    if ((width_px == 0u) || (height_px == 0u) || (scales == NULL)
        || (config == NULL) || (scale_count == 0u)
        || (scale_count > SEEKER_V7_MAX_SCALES)
        || (config->noise_variance_px2 == 0u)
        || (config->min_score_z2_q8 == 0u)
        || (config->min_score_z2_q8 > SEEKER_V7_MAX_SCORE_Z2_Q8)
        || (config->max_candidates == 0u)
        || (config->max_candidates > SEEKER_V7_MAX_CANDIDATES)) {
        return false;
    }
    for (scale_index = 0u; scale_index < scale_count; ++scale_index) {
        if (!valid_scale(&scales[scale_index])
            || (scales[scale_index].surround_diameter_px > width_px)
            || (scales[scale_index].surround_diameter_px > height_px)) {
            return false;
        }
    }
    return true;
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
    if ((layout == NULL)
        || !valid_scales_and_config(width_px, height_px, scales, scale_count,
                                    config)
        || ((config->area_size_px != SEEKER_V7_MIN_AREA_SIZE_PX)
            && (config->area_size_px != SEEKER_V7_MAX_AREA_SIZE_PX))
        || (config->cell_size_px < config->area_size_px)
        || (config->cell_size_px > SEEKER_V7_MAX_CELL_SIZE_PX)
        || ((config->cell_size_px % config->area_size_px) != 0u)) {
        return false;
    }

    memset(layout, 0, sizeof(*layout));

    layout->cell_columns = (uint16_t)(
        ((uint32_t)width_px + config->cell_size_px - 1u) / config->cell_size_px);
    layout->cell_rows = (uint16_t)(
        ((uint32_t)height_px + config->cell_size_px - 1u) / config->cell_size_px);
    if (!size_multiply(layout->cell_columns, layout->cell_rows,
                       &layout->cell_count)
        || !size_multiply(layout->cell_count, 1u,
                          &layout->sparse_candidate_count)
        || !aligned_size_add(&total_bytes, layout->cell_count,
                             sizeof(seeker_v7_candidate_t))
        || !aligned_size_add(&total_bytes, layout->cell_count,
                             sizeof(cell_dark_area_t))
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

static bool describe_grid_workspace(
    uint16_t width_px,
    uint16_t height_px,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config,
    grid_workspace_layout_t *layout)
{
    size_t total_bytes = 0u;
    uint16_t block_size_px;

    if ((layout == NULL)
        || !valid_scales_and_config(width_px, height_px, scales, scale_count,
                                    config)) {
        return false;
    }
    block_size_px = config->cell_size_px;
    if (((block_size_px != 2u) && (block_size_px != 4u) && (block_size_px != 8u)
         && (block_size_px != 16u) && (block_size_px != 32u))
        || ((width_px % block_size_px) != 0u)
        || ((height_px % block_size_px) != 0u)
        || (width_px < block_size_px * 5u)
        || (height_px < block_size_px * 5u)) {
        return false;
    }
    memset(layout, 0, sizeof(*layout));
    layout->block_columns = (uint16_t)(width_px / block_size_px);
    layout->block_rows = (uint16_t)(height_px / block_size_px);
    layout->block_size_px = (uint8_t)block_size_px;
    if (!size_multiply(layout->block_columns, layout->block_rows,
                       &layout->block_count)
        || !aligned_size_add(&total_bytes, layout->block_count,
                             sizeof(grid_block_t))
        || !aligned_size_add(&total_bytes, layout->block_columns,
                             sizeof(grid_column_moments_t))
        || !aligned_size_add(&total_bytes, SEEKER_V7_GRID_SCORE_BINS,
                             sizeof(uint16_t))
        || !aligned_size_add(&total_bytes, SEEKER_V7_GRID_SHORTLIST,
                             sizeof(seeker_v7_candidate_t))
        || (total_bytes > UINT32_MAX - (SEEKER_V7_ALIGNMENT - 1u))) {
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
    layout->cell_dark_areas = (cell_dark_area_t *)take_workspace(
        &cursor, layout->cell_count, sizeof(cell_dark_area_t));
    layout->sparse_candidates = (sparse_candidate_t *)take_workspace(
        &cursor, layout->sparse_candidate_count, sizeof(sparse_candidate_t));
    return (layout->cell_peaks != NULL)
        && (layout->cell_dark_areas != NULL)
        && (layout->sparse_candidates != NULL);
}

static bool assign_grid_workspace(
    void *workspace,
    size_t workspace_bytes,
    grid_workspace_layout_t *layout)
{
    workspace_cursor_t cursor = {
        .cursor = (uint8_t *)workspace,
        .remaining_bytes = workspace_bytes,
    };

    layout->blocks = (grid_block_t *)take_workspace(
        &cursor, layout->block_count, sizeof(grid_block_t));
    layout->column_moments = (grid_column_moments_t *)take_workspace(
        &cursor, layout->block_columns, sizeof(grid_column_moments_t));
    layout->score_histogram = (uint16_t *)take_workspace(
        &cursor, SEEKER_V7_GRID_SCORE_BINS, sizeof(uint16_t));
    layout->exact_peaks = (seeker_v7_candidate_t *)take_workspace(
        &cursor, SEEKER_V7_GRID_SHORTLIST, sizeof(seeker_v7_candidate_t));
    return (layout->blocks != NULL) && (layout->column_moments != NULL)
        && (layout->score_histogram != NULL) && (layout->exact_peaks != NULL);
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

    if (candidate_contrast != current_contrast) {
        return candidate_contrast > current_contrast;
    }
    if (candidate->score_z2_q8 != current->score_z2_q8) {
        return candidate->score_z2_q8 > current->score_z2_q8;
    }
    if (candidate->y_px != current->y_px) {
        return candidate->y_px < current->y_px;
    }
    return candidate->x_px < current->x_px;
}

static cell_dark_area_t measure_dark_area(
    const uint8_t *image,
    size_t stride_bytes,
    uint16_t start_x_px,
    uint16_t start_y_px,
    uint16_t area_size_px,
    seeker_v7_metrics_t *metrics)
{
    uint32_t sum = 0u;
    uint32_t sum_x = 0u;
    uint32_t sum_y = 0u;
    uint16_t maximum = 0u;
    uint16_t y_px;
#if defined(__ARM_FEATURE_MVE)
    uint16x8_t x_offsets = vidupq_n_u16(0u, 1);
#endif

    for (y_px = start_y_px;
         y_px < (uint16_t)(start_y_px + area_size_px);
         ++y_px) {
        const uint8_t *row = image + (size_t)y_px * stride_bytes + start_x_px;
#if defined(__ARM_FEATURE_MVE)
        if (area_size_px == SEEKER_V7_MAX_AREA_SIZE_PX) {
            uint16x8_t pixels = vldrbq_u16(row);
            uint32_t row_sum = vaddvq_u16(pixels);

            sum += row_sum;
            sum_x += vmladavq_u16(pixels, x_offsets);
            sum_y += row_sum * (y_px - start_y_px);
            maximum = vmaxvq_u16(maximum, pixels);
            continue;
        }
#endif
        {
        uint16_t x_px;

        for (x_px = 0u; x_px < area_size_px; ++x_px) {
            uint8_t pixel = row[x_px];

            sum += pixel;
            sum_x += (uint32_t)pixel * x_px;
            sum_y += (uint32_t)pixel * (y_px - start_y_px);
            if (pixel > maximum) {
                maximum = pixel;
            }
        }
        }
    }
    {
        uint32_t area_px2 = (uint32_t)area_size_px * area_size_px;

        metrics->pixels_evaluated += area_px2;
        metrics->source_bytes_read += area_px2;
    }
    {
        uint32_t area_px2 = (uint32_t)area_size_px * area_size_px;
        uint32_t dark_weight = maximum * area_px2 - sum;
        uint16_t center_x_px = (uint16_t)(
            start_x_px + area_size_px / 2u);
        uint16_t center_y_px = (uint16_t)(
            start_y_px + area_size_px / 2u);

        if (dark_weight != 0u) {
            uint32_t coordinate_sum = area_px2 * (area_size_px - 1u) / 2u;
            uint32_t dark_x = maximum * coordinate_sum - sum_x;
            uint32_t dark_y = maximum * coordinate_sum - sum_y;

            center_x_px = (uint16_t)(start_x_px
                + (dark_x + dark_weight / 2u) / dark_weight);
            center_y_px = (uint16_t)(start_y_px
                + (dark_y + dark_weight / 2u) / dark_weight);
        }
        return (cell_dark_area_t) {
            .center_x_px = center_x_px,
            .center_y_px = center_y_px,
            .area_sum = (uint16_t)sum,
            .internal_darkness_sum = (uint16_t)dark_weight,
            .valid = 1u,
        };
    }
}

static grid_block_measurement_t finish_grid_block_measurement(
    uint32_t sum,
    uint32_t sum_x,
    uint32_t sum_y,
    uint16_t maximum,
    uint8_t block_size_px,
    seeker_v7_metrics_t *metrics)
{
    uint32_t area_px2 = (uint32_t)block_size_px * block_size_px;
    uint32_t dark_weight = maximum * area_px2 - sum;
    uint32_t center_x_offset_px = block_size_px / 2u;
    uint32_t center_y_offset_px = block_size_px / 2u;

    metrics->pixels_evaluated += area_px2;
    metrics->source_bytes_read += area_px2;
    if (dark_weight != 0u) {
        uint32_t coordinate_sum = area_px2 * (block_size_px - 1u) / 2u;
        uint32_t dark_x = maximum * coordinate_sum - sum_x;
        uint32_t dark_y = maximum * coordinate_sum - sum_y;

        center_x_offset_px = (dark_x + dark_weight / 2u) / dark_weight;
        center_y_offset_px = (dark_y + dark_weight / 2u) / dark_weight;
    }
    return (grid_block_measurement_t) {
        .sum = sum,
        .internal_darkness_sum = dark_weight,
        .center_x_offset_px = (uint8_t)center_x_offset_px,
        .center_y_offset_px = (uint8_t)center_y_offset_px,
    };
}

static grid_block_measurement_t measure_small_grid_block(
    const uint8_t *image,
    size_t stride_bytes,
    uint16_t start_x_px,
    uint16_t start_y_px,
    uint8_t block_size_px,
    seeker_v7_metrics_t *metrics)
{
    uint32_t sum = 0u;
    uint32_t sum_x = 0u;
    uint32_t sum_y = 0u;
    uint16_t maximum = 0u;
    uint16_t y_offset_px;

    if (block_size_px == 4u) {
        for (y_offset_px = 0u; y_offset_px < 4u; ++y_offset_px) {
            const uint8_t *row = image
                + (size_t)(start_y_px + y_offset_px) * stride_bytes
                + start_x_px;
            uint8_t pixel_0 = row[0];
            uint8_t pixel_1 = row[1];
            uint8_t pixel_2 = row[2];
            uint8_t pixel_3 = row[3];
            uint32_t row_sum
                = (uint32_t)pixel_0 + pixel_1 + pixel_2 + pixel_3;

            sum += row_sum;
            sum_x += (uint32_t)pixel_1 + (uint32_t)pixel_2 * 2u
                + (uint32_t)pixel_3 * 3u;
            sum_y += row_sum * y_offset_px;
            if (pixel_0 > maximum) {
                maximum = pixel_0;
            }
            if (pixel_1 > maximum) {
                maximum = pixel_1;
            }
            if (pixel_2 > maximum) {
                maximum = pixel_2;
            }
            if (pixel_3 > maximum) {
                maximum = pixel_3;
            }
        }
    } else {
        for (y_offset_px = 0u; y_offset_px < 2u; ++y_offset_px) {
            const uint8_t *row = image
                + (size_t)(start_y_px + y_offset_px) * stride_bytes
                + start_x_px;
            uint8_t pixel_0 = row[0];
            uint8_t pixel_1 = row[1];
            uint32_t row_sum = (uint32_t)pixel_0 + pixel_1;

            sum += row_sum;
            sum_x += pixel_1;
            sum_y += row_sum * y_offset_px;
            if (pixel_0 > maximum) {
                maximum = pixel_0;
            }
            if (pixel_1 > maximum) {
                maximum = pixel_1;
            }
        }
    }
    return finish_grid_block_measurement(
        sum, sum_x, sum_y, maximum, block_size_px, metrics);
}

static grid_block_measurement_t measure_grid_block(
    const uint8_t *image,
    size_t stride_bytes,
    uint16_t start_x_px,
    uint16_t start_y_px,
    uint8_t block_size_px,
    seeker_v7_metrics_t *metrics)
{
    uint32_t sum = 0u;
    uint32_t sum_x = 0u;
    uint32_t sum_y = 0u;
    uint16_t maximum = 0u;
    uint16_t y_offset_px;

    for (y_offset_px = 0u; y_offset_px < block_size_px; ++y_offset_px) {
        const uint8_t *row = image
            + (size_t)(start_y_px + y_offset_px) * stride_bytes + start_x_px;
        uint16_t x_offset_px = 0u;
        uint32_t row_sum = 0u;

#if defined(__ARM_FEATURE_MVE)
        if (block_size_px >= 8u) {
            uint16x8_t x_offsets = vidupq_n_u16(0u, 1);

            for (; x_offset_px < block_size_px; x_offset_px += 8u) {
                uint16x8_t pixels = vldrbq_u16(row + x_offset_px);
                uint32_t vector_sum = vaddvq_u16(pixels);

                row_sum += vector_sum;
                sum_x += vmladavq_u16(pixels, x_offsets);
                maximum = vmaxvq_u16(maximum, pixels);
                x_offsets = vaddq_n_u16(x_offsets, 8u);
            }
        }
#endif
        for (; x_offset_px < block_size_px; ++x_offset_px) {
            uint8_t pixel = row[x_offset_px];

            row_sum += pixel;
            sum_x += (uint32_t)pixel * x_offset_px;
            if (pixel > maximum) {
                maximum = pixel;
            }
        }
        sum += row_sum;
        sum_y += row_sum * y_offset_px;
    }
    return finish_grid_block_measurement(
        sum, sum_x, sum_y, maximum, block_size_px, metrics);
}

static void build_grid_blocks(
    const uint8_t *image,
    size_t stride_bytes,
    grid_workspace_layout_t *layout,
    seeker_v7_metrics_t *metrics)
{
    uint16_t block_y;

    for (block_y = 0u; block_y < layout->block_rows; ++block_y) {
        uint16_t block_x;

        for (block_x = 0u; block_x < layout->block_columns; ++block_x) {
            uint16_t start_x_px = (uint16_t)(block_x * layout->block_size_px);
            uint16_t start_y_px = (uint16_t)(block_y * layout->block_size_px);
            uint32_t area_px2 = (uint32_t)layout->block_size_px
                * layout->block_size_px;
            grid_block_measurement_t area = layout->block_size_px <= 4u
                ? measure_small_grid_block(
                    image, stride_bytes, start_x_px, start_y_px,
                    layout->block_size_px, metrics)
                : measure_grid_block(
                    image, stride_bytes, start_x_px, start_y_px,
                    layout->block_size_px, metrics);
            grid_block_t *block = &layout->blocks[
                (size_t)block_y * layout->block_columns + block_x];

            block->mean = (uint8_t)((area.sum + area_px2 / 2u) / area_px2);
            block->support_or_score_q8 = (uint16_t)(
                (area.internal_darkness_sum + area_px2 / 2u) / area_px2);
            block->center_x_offset_px = area.center_x_offset_px;
            block->center_y_offset_px = area.center_y_offset_px;
        }
    }
}

static void score_grid_blocks(
    const seeker_v7_config_t *config,
    grid_workspace_layout_t *layout)
{
    uint16_t block_x;
    uint16_t block_y;

    for (block_x = 0u; block_x < layout->block_columns; ++block_x) {
        grid_column_moments_t *column = &layout->column_moments[block_x];

        column->sum_5 = 0u;
        column->sum_3 = 0u;
        column->square_sum_5 = 0u;
        column->square_sum_3 = 0u;
        for (block_y = 0u; block_y < 5u; ++block_y) {
            uint32_t mean = layout->blocks[
                (size_t)block_y * layout->block_columns + block_x].mean;

            column->sum_5 = (uint16_t)(column->sum_5 + mean);
            column->square_sum_5 += mean * mean;
            if ((block_y > 0u) && (block_y < 4u)) {
                column->sum_3 = (uint16_t)(column->sum_3 + mean);
                column->square_sum_3 += mean * mean;
            }
        }
    }
    for (block_y = 2u; block_y + 2u < layout->block_rows; ++block_y) {
        uint32_t window_sum_5 = 0u;
        uint32_t window_sum_3 = 0u;
        uint32_t window_square_sum_5 = 0u;
        uint32_t window_square_sum_3 = 0u;

        for (block_x = 0u; block_x < 5u; ++block_x) {
            const grid_column_moments_t *column
                = &layout->column_moments[block_x];

            window_sum_5 += column->sum_5;
            window_square_sum_5 += column->square_sum_5;
            if ((block_x > 0u) && (block_x < 4u)) {
                window_sum_3 += column->sum_3;
                window_square_sum_3 += column->square_sum_3;
            }
        }
        for (block_x = 2u; block_x + 2u < layout->block_columns; ++block_x) {
            size_t block_index = (size_t)block_y * layout->block_columns
                + block_x;
            grid_block_t *center = &layout->blocks[block_index];
            uint16_t internal_support = center->support_or_score_q8;
            uint32_t ring_sum = window_sum_5 - window_sum_3;
            uint32_t ring_square_sum
                = window_square_sum_5 - window_square_sum_3;

            if (block_x + 3u < layout->block_columns) {
                const grid_column_moments_t *leaving_5
                    = &layout->column_moments[block_x - 2u];
                const grid_column_moments_t *entering_5
                    = &layout->column_moments[block_x + 3u];
                const grid_column_moments_t *leaving_3
                    = &layout->column_moments[block_x - 1u];
                const grid_column_moments_t *entering_3
                    = &layout->column_moments[block_x + 2u];

                window_sum_5 += entering_5->sum_5;
                window_sum_5 -= leaving_5->sum_5;
                window_square_sum_5 += entering_5->square_sum_5;
                window_square_sum_5 -= leaving_5->square_sum_5;
                window_sum_3 += entering_3->sum_3;
                window_sum_3 -= leaving_3->sum_3;
                window_square_sum_3 += entering_3->square_sum_3;
                window_square_sum_3 -= leaving_3->square_sum_3;
            }
            center->support_or_score_q8 = 0u;
            {
                int32_t signed_delta = (int32_t)ring_sum
                    - (int32_t)center->mean * 16;

                if (signed_delta > 0) {
                    uint16_t local_contrast = (uint16_t)(
                        (signed_delta + 8) / 16);
                    uint16_t area_support = internal_support;
                    uint32_t variance_numerator;
                    uint32_t variance_floor = 256u
                        * config->noise_variance_px2;
                    uint64_t score_numerator;
                    uint32_t score_z2_q8;

                    if (local_contrast > area_support) {
                        area_support = local_contrast;
                    }
                    if ((uint32_t)area_support * area_support
                        < config->noise_variance_px2) {
                        continue;
                    }
                    variance_numerator = ring_square_sum * 16u
                        - ring_sum * ring_sum;
                    if (variance_numerator < variance_floor) {
                        variance_numerator = variance_floor;
                    }
                    score_numerator = (uint64_t)signed_delta
                        * (uint32_t)signed_delta
                        << SEEKER_V7_SCORE_Q_BITS;
                    score_z2_q8 = (uint32_t)(
                        score_numerator / variance_numerator);
                    if (score_z2_q8 < config->min_score_z2_q8) {
                        continue;
                    }
                    if (score_z2_q8 > SEEKER_V7_MAX_SCORE_Z2_Q8) {
                        score_z2_q8 = SEEKER_V7_MAX_SCORE_Z2_Q8;
                    }
                    center->support_or_score_q8 = (uint16_t)score_z2_q8;
                    ++layout->score_histogram[score_z2_q8];
                }
            }
        }
        if (block_y + 3u < layout->block_rows) {
            for (block_x = 0u; block_x < layout->block_columns; ++block_x) {
                grid_column_moments_t *column
                    = &layout->column_moments[block_x];
                uint32_t leaving_5 = layout->blocks[
                    (size_t)(block_y - 2u) * layout->block_columns
                    + block_x].mean;
                uint32_t entering_5 = layout->blocks[
                    (size_t)(block_y + 3u) * layout->block_columns
                    + block_x].mean;
                uint32_t leaving_3 = layout->blocks[
                    (size_t)(block_y - 1u) * layout->block_columns
                    + block_x].mean;
                uint32_t entering_3 = layout->blocks[
                    (size_t)(block_y + 2u) * layout->block_columns
                    + block_x].mean;

                column->sum_5 = (uint16_t)(
                    column->sum_5 + entering_5 - leaving_5);
                column->square_sum_5 += entering_5 * entering_5;
                column->square_sum_5 -= leaving_5 * leaving_5;
                column->sum_3 = (uint16_t)(
                    column->sum_3 + entering_3 - leaving_3);
                column->square_sum_3 += entering_3 * entering_3;
                column->square_sum_3 -= leaving_3 * leaving_3;
            }
        }
    }
}

static void find_cell_dark_areas(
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
            cell_dark_area_t darkest = {
                .center_x_px = 0u,
                .center_y_px = 0u,
                .area_sum = UINT16_MAX,
                .area_contrast_sum = 0u,
                .internal_darkness_sum = 0u,
                .valid = 0u,
            };
            uint32_t cell_area_sum = 0u;
            uint16_t area_count = 0u;
            uint16_t area_y_px;

            for (area_y_px = start_y_px;
                 (uint32_t)area_y_px + config->area_size_px <= end_y_px;
                 area_y_px = (uint16_t)(area_y_px + config->area_size_px)) {
                uint16_t area_x_px;

                for (area_x_px = start_x_px;
                     (uint32_t)area_x_px + config->area_size_px <= end_x_px;
                     area_x_px = (uint16_t)(area_x_px + config->area_size_px)) {
                    cell_dark_area_t area = measure_dark_area(
                        image, stride_bytes, area_x_px, area_y_px,
                        config->area_size_px, metrics);

                    cell_area_sum += area.area_sum;
                    ++area_count;
                    if ((darkest.valid == 0u)
                        || (area.area_sum < darkest.area_sum)) {
                        darkest = area;
                    }
                }
            }
            if (darkest.valid != 0u) {
                darkest.area_contrast_sum = (uint16_t)(
                    cell_area_sum / area_count - darkest.area_sum);
            }
            layout->cell_dark_areas[
                (size_t)cell_y * layout->cell_columns + cell_x] = darkest;
        }
    }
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
        const cell_dark_area_t *area = &layout->cell_dark_areas[cell_index];
        sparse_candidate_t *dark = &layout->sparse_candidates[cell_index];
        uint8_t scale_index;

        if (area->valid == 0u) {
            continue;
        }
        for (scale_index = 0u; scale_index < scale_count; ++scale_index) {
            uint16_t core_radius_px = (uint16_t)(
                scales[scale_index].core_diameter_px / 2u);
            uint16_t surround_radius_px = (uint16_t)(
                scales[scale_index].surround_diameter_px / 2u);
            int32_t signed_delta;

            if (sparse_delta(image, width_px, height_px, stride_bytes,
                             area->center_x_px, area->center_y_px,
                             core_radius_px, surround_radius_px,
                             &signed_delta, metrics)
                && (signed_delta < 0)) {
                update_sparse_candidate(
                    dark, area->center_x_px, area->center_y_px,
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
        size_t cell_index = sparse_index;
        const cell_dark_area_t *area = &layout->cell_dark_areas[cell_index];
        uint16_t area_support_sum = area->area_contrast_sum
            > area->internal_darkness_sum
                ? area->area_contrast_sum : area->internal_darkness_sum;
        seeker_v7_candidate_t candidate;

        if (sparse->cheap_score == 0u) {
            continue;
        }
        ++metrics->provisional_peaks;
        if (square_u64(area_support_sum)
            < (uint64_t)config->noise_variance_px2
                * config->area_size_px * config->area_size_px
                * config->area_size_px * config->area_size_px) {
            continue;
        }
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

static uint16_t grid_shortlist_cutoff(
    const grid_workspace_layout_t *layout)
{
    uint32_t retained = 0u;
    uint16_t score_q8 = SEEKER_V7_MAX_SCORE_Z2_Q8;

    while (score_q8 != 0u) {
        retained += layout->score_histogram[score_q8];
        if (retained >= SEEKER_V7_GRID_SHORTLIST) {
            return score_q8;
        }
        --score_q8;
    }
    return 1u;
}

static void evaluate_grid_block(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config,
    grid_workspace_layout_t *layout,
    uint16_t block_x,
    uint16_t block_y,
    seeker_v7_metrics_t *metrics)
{
    const grid_block_t *block = &layout->blocks[
        (size_t)block_y * layout->block_columns + block_x];
    uint16_t x_px = (uint16_t)(
        block_x * layout->block_size_px + block->center_x_offset_px);
    uint16_t y_px = (uint16_t)(
        block_y * layout->block_size_px + block->center_y_offset_px);
    sparse_candidate_t sparse = {0};
    uint8_t scale_index;

    ++metrics->provisional_peaks;
    for (scale_index = 0u; scale_index < scale_count; ++scale_index) {
        uint16_t core_radius_px = (uint16_t)(
            scales[scale_index].core_diameter_px / 2u);
        uint16_t surround_radius_px = (uint16_t)(
            scales[scale_index].surround_diameter_px / 2u);
        int32_t signed_delta;

        if (sparse_delta(image, width_px, height_px, stride_bytes,
                         x_px, y_px, core_radius_px, surround_radius_px,
                         &signed_delta, metrics)
            && (signed_delta < 0)) {
            update_sparse_candidate(
                &sparse, x_px, y_px,
                (uint8_t)scales[scale_index].core_diameter_px,
                scale_index, -1, signed_delta);
        }
    }
    if ((sparse.cheap_score == 0u)
        || ((square_u64(sparse.cheap_score) << SEEKER_V7_SCORE_Q_BITS)
            < (uint64_t)config->min_score_z2_q8
                * SEEKER_V7_SPARSE_NOISE_WEIGHT
                * config->noise_variance_px2)) {
        return;
    }
    ++metrics->exact_scores_evaluated;
    if (exact_candidate(image, width_px, height_px, stride_bytes,
                        &scales[sparse.scale_index], sparse.scale_index,
                        config, &sparse,
                        &layout->exact_peaks[layout->exact_peak_count], metrics)) {
        ++metrics->threshold_hits;
        ++layout->exact_peak_count;
    }
}

static void evaluate_grid_shortlist(
    const uint8_t *image,
    uint16_t width_px,
    uint16_t height_px,
    size_t stride_bytes,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config,
    grid_workspace_layout_t *layout,
    seeker_v7_metrics_t *metrics)
{
    uint16_t cutoff_q8 = grid_shortlist_cutoff(layout);
    uint8_t pass;

    for (pass = 0u;
         (pass < 2u) && (metrics->provisional_peaks < SEEKER_V7_GRID_SHORTLIST);
         ++pass) {
        uint16_t block_y;

        for (block_y = 2u;
             (block_y + 2u < layout->block_rows)
                 && (metrics->provisional_peaks < SEEKER_V7_GRID_SHORTLIST);
             ++block_y) {
            uint16_t block_x;

            for (block_x = 2u;
                 (block_x + 2u < layout->block_columns)
                     && (metrics->provisional_peaks < SEEKER_V7_GRID_SHORTLIST);
                 ++block_x) {
                uint16_t score_q8 = layout->blocks[
                    (size_t)block_y * layout->block_columns
                    + block_x].support_or_score_q8;
                bool selected = pass == 0u
                    ? score_q8 > cutoff_q8 : score_q8 == cutoff_q8;

                if (selected) {
                    evaluate_grid_block(
                        image, width_px, height_px, stride_bytes,
                        scales, scale_count, config, layout,
                        block_x, block_y, metrics);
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

static void select_candidate_array(
    seeker_v7_candidate_t *peaks,
    size_t peak_count,
    const seeker_v7_config_t *config,
    seeker_v7_candidate_t *candidates,
    uint8_t candidate_capacity,
    seeker_v7_metrics_t *metrics)
{
    uint8_t limit = config->max_candidates;
    uint8_t selected_count = 0u;
    size_t peak_index;

    if (limit > candidate_capacity) {
        limit = candidate_capacity;
    }
    for (peak_index = 0u; peak_index < peak_count; ++peak_index) {
        if (peaks[peak_index].score_z2_q8 != 0u) {
            ++metrics->populated_cells;
        }
    }
    while (selected_count < limit) {
        seeker_v7_candidate_t *best = NULL;

        for (peak_index = 0u; peak_index < peak_count; ++peak_index) {
            seeker_v7_candidate_t *candidate = &peaks[peak_index];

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
    memset(layout.cell_dark_areas, 0,
           layout.cell_count * sizeof(*layout.cell_dark_areas));
    memset(layout.sparse_candidates, 0,
           layout.sparse_candidate_count * sizeof(*layout.sparse_candidates));
    profile_cycles_finish(&metrics->setup_cycles, started_cycles);
    metrics->workspace_peak_bytes = (uint32_t)required_bytes;

    started_cycles = profile_cycles_now();
    find_cell_dark_areas(image, width_px, height_px, stride_bytes,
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
    select_candidate_array(layout.cell_peaks, layout.cell_count,
                           config, candidates, candidate_capacity, metrics);
    profile_cycles_finish(&metrics->nms_cycles, started_cycles);
    return SEEKER_V7_OK;
}

size_t seeker_v7_grid_workspace_bytes(
    uint16_t width_px,
    uint16_t height_px,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config)
{
    grid_workspace_layout_t layout;

    if (!describe_grid_workspace(width_px, height_px, scales, scale_count,
                                 config, &layout)) {
        return 0u;
    }
    return layout.payload_bytes + (SEEKER_V7_ALIGNMENT - 1u);
}

seeker_v7_status_t seeker_v7_grid_scan(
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
    grid_workspace_layout_t layout;
    size_t required_bytes;
    uint32_t started_cycles;

    if ((image == NULL) || (workspace == NULL) || (candidates == NULL)
        || (metrics == NULL) || (stride_bytes < width_px)
        || (candidate_capacity == 0u)
        || !describe_grid_workspace(width_px, height_px, scales, scale_count,
                                    config, &layout)) {
        return SEEKER_V7_INVALID_ARGUMENT;
    }
    required_bytes = layout.payload_bytes + (SEEKER_V7_ALIGNMENT - 1u);
    if ((workspace_bytes < required_bytes)
        || !assign_grid_workspace(workspace, workspace_bytes, &layout)) {
        return SEEKER_V7_WORKSPACE_TOO_SMALL;
    }

    memset(metrics, 0, sizeof(*metrics));
    started_cycles = profile_cycles_now();
    memset(candidates, 0, (size_t)candidate_capacity * sizeof(*candidates));
    memset(layout.blocks, 0, layout.block_count * sizeof(*layout.blocks));
    memset(layout.score_histogram, 0,
           SEEKER_V7_GRID_SCORE_BINS * sizeof(*layout.score_histogram));
    memset(layout.exact_peaks, 0,
           SEEKER_V7_GRID_SHORTLIST * sizeof(*layout.exact_peaks));
    profile_cycles_finish(&metrics->setup_cycles, started_cycles);
    metrics->workspace_peak_bytes = (uint32_t)required_bytes;

    started_cycles = profile_cycles_now();
    build_grid_blocks(image, stride_bytes, &layout, metrics);
    profile_cycles_finish(&metrics->extrema_cycles, started_cycles);
    started_cycles = profile_cycles_now();
    score_grid_blocks(config, &layout);
    profile_cycles_finish(&metrics->sparse_cycles, started_cycles);
    started_cycles = profile_cycles_now();
    evaluate_grid_shortlist(
        image, width_px, height_px, stride_bytes,
        scales, scale_count, config, &layout, metrics);
    profile_cycles_finish(&metrics->exact_cycles, started_cycles);
    started_cycles = profile_cycles_now();
    select_candidate_array(layout.exact_peaks, layout.exact_peak_count,
                           config, candidates, candidate_capacity, metrics);
    profile_cycles_finish(&metrics->nms_cycles, started_cycles);
    return SEEKER_V7_OK;
}
