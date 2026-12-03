#ifndef SEEKER_V7_PROPOSAL_H
#define SEEKER_V7_PROPOSAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SEEKER_V7_SCORE_Q_BITS 8u
#define SEEKER_V7_MAX_SCALES 4u
#define SEEKER_V7_MAX_CANDIDATES 16u
#define SEEKER_V7_MAX_DIAMETER_PX 31u
#define SEEKER_V7_GRID_BLOCK_SIZE_PX 8u
#define SEEKER_V7_GRID_MIN_BLOCK_SIZE_PX 2u
#define SEEKER_V7_GRID_MAX_BLOCK_SIZE_PX 32u

typedef enum {
    SEEKER_V7_OK = 0,
    SEEKER_V7_INVALID_ARGUMENT = -1,
    SEEKER_V7_WORKSPACE_TOO_SMALL = -2
} seeker_v7_status_t;

typedef struct {
    uint16_t core_diameter_px;
    uint16_t surround_diameter_px;
} seeker_v7_scale_t;

typedef struct {
    uint16_t area_size_px;
    uint16_t cell_size_px;
    uint16_t nms_radius_px;
    uint16_t noise_variance_px2;
    uint16_t min_score_z2_q8;
    uint8_t max_candidates;
} seeker_v7_config_t;

typedef struct {
    uint16_t x_px;
    uint16_t y_px;
    uint8_t scale_index;
    int8_t polarity;
    uint32_t score_z2_q8;
    int32_t contrast_q8;
} seeker_v7_candidate_t;

typedef struct {
    uint32_t pixels_evaluated;
    uint32_t provisional_peaks;
    uint32_t exact_scores_evaluated;
    uint32_t setup_cycles;
    uint32_t extrema_cycles;
    uint32_t sparse_cycles;
    uint32_t exact_cycles;
    uint32_t nms_cycles;
    uint32_t threshold_hits;
    uint32_t populated_cells;
    uint32_t workspace_peak_bytes;
    uint32_t candidate_count;
    uint64_t source_bytes_read;
} seeker_v7_metrics_t;

/* Return required workspace; scales/config must be non-null and valid. */
size_t seeker_v7_proposal_workspace_bytes(
    uint16_t width_px,
    uint16_t height_px,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config);

/* Find native-pixel candidates; all buffers must be non-null and non-overlapping. */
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
    seeker_v7_metrics_t *metrics);

/* Return workspace for a 2/4/8/16/32 response grid; dimensions must align. */
size_t seeker_v7_grid_workspace_bytes(
    uint16_t width_px,
    uint16_t height_px,
    const seeker_v7_scale_t *scales,
    uint8_t scale_count,
    const seeker_v7_config_t *config);

/* Find candidates through a locally normalized 2/4/8/16/32 response grid. */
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
    seeker_v7_metrics_t *metrics);

#ifdef __cplusplus
}
#endif

#endif
