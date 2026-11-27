#ifndef VESIN_CUDA_CELL_LIST_HPP
#define VESIN_CUDA_CELL_LIST_HPP

#include <cstddef>
#include <cstdint>

#include <gpulite/gpulite.hpp>

#include "vesin.h"

#include "./scan.hpp"

// defined in kernels/cell_list.cuh
struct VesinCudaCellGridKey;
struct VesinCudaCellGridInfo;

namespace vesin::cuda {

struct VerletCandidatesCUDA;

/// Most blocks used for the first pass of the bounding box reduction. The
/// second pass reduces this many partials in a single block, and the scratch
/// buffer holding them is allocated once at this size (48 kB).
static constexpr size_t MAX_BOUNDING_BOX_BLOCKS = 1024;

/// @brief Buffers for cell list-based neighbor search
struct CellListBuffersCUDA {
    size_t points_capacity = 0; // Capacity for point-related arrays
    size_t cells_capacity = 0;  // Capacity for cell-related arrays

    // Per-particle arrays (device)
    int32_t* d_cell_indices = nullptr;    // [points_capacity] linear cell index per particle
    int32_t* d_particle_shifts = nullptr; // [points_capacity * 3] shift applied to wrap into cell

    // Number of points in each cell, and the index of the first point of each
    // cell in the sorted arrays below. There is one more entry than there are
    // cells, so that the points of cell `c` are in `[cell_counts.d_offsets[c],
    // cell_counts.d_offsets[c + 1])`.
    CountsPrefixSumCUDA cell_counts;
    int32_t* d_cell_offsets = nullptr; // [cells_capacity] working copy for scatter

    // Sorted particle data (device, for coalesced memory access)
    double* d_wrapped_positions = nullptr;    // [points_capacity * 3] positions wrapped into cell
    int32_t* d_sorted_indices = nullptr;      // [points_capacity] original particle indices
    int32_t* d_sorted_shifts = nullptr;       // [points_capacity * 3] shifts for sorted particles
    int32_t* d_sorted_cell_indices = nullptr; // [points_capacity] cell indices in sorted order

    // Cell grid and search stencil, computed on device by `compute_cell_grid`
    // (see kernels/cell_list.cuh)
    VesinCudaCellGridKey* d_grid_key = nullptr;   // [1] parameters used to compute the grid
    VesinCudaCellGridInfo* d_grid_info = nullptr; // [1] the grid itself
    int32_t* d_stencil_rows = nullptr;   // [VESIN_MAX_STENCIL_ROWS * 4] rows of the search stencil

    double* d_face_distances = nullptr; // [3] distances between faces of the box
    double* d_bounding_min = nullptr;   // [3] bottom of the bounding box

    // [MAX_BOUNDING_BOX_BLOCKS * 6] per-block partial bounding boxes
    double* d_bbox_partials = nullptr;

    // [9] bounds on the periodic shifts of the pairs, see `pair_shift_bounds`
    int32_t* d_shift_bounds = nullptr;

    void allocate(size_t n_points, size_t n_cells, cudaStream_t stream);

    CellListBuffersCUDA() = default;
    ~CellListBuffersCUDA();

    CellListBuffersCUDA(CellListBuffersCUDA&& other) noexcept;
    CellListBuffersCUDA& operator=(CellListBuffersCUDA&& other) noexcept;

    CellListBuffersCUDA(const CellListBuffersCUDA&) = delete;
    CellListBuffersCUDA& operator=(const CellListBuffersCUDA&) = delete;
};

/// Compute the neighbor list with the cell list algorithm, writing the pairs
/// in `neighbors`. The output is sorted by construction.
///
/// `check_box` must have been called before this function: the cell list uses
/// the inverse of the box it computes, and `all_periodic` allows to skip the
/// calculation of the bounding box of the points when all directions are
/// periodic.
void cell_list_neighbors(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    bool all_periodic,
    VesinNeighborList& neighbors
);

/// Compute all the pairs within `options.cutoff` with the cell list, storing
/// them as Verlet list candidates in `candidates`. Returns `false` if some of
/// the pairs could not be represented in `VerletCandidatesCUDA` (very large
/// periodic shifts), in which case `candidates` is invalid.
///
/// Like for `cell_list_neighbors`, `check_box` must have been called before
/// this function.
bool cell_list_candidates(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    bool all_periodic,
    VesinNeighborList& neighbors,
    VerletCandidatesCUDA& candidates
);

} // namespace vesin::cuda


#endif // VESIN_CUDA_CELL_LIST_HPP
