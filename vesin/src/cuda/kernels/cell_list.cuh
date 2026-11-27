#ifndef VESIN_CUDA_CELL_LIST_CUH
#define VESIN_CUDA_CELL_LIST_CUH

#include <cstddef>

#include "integer.cuh"

// Block size for the two bounding box kernels. Must be a power of two, for
// their tree reduction. This is also used to size their shared memory.
#define VESIN_BOUNDING_BOX_BLOCK 256

// Most rows the search stencil can hold (`CellListBuffersCUDA::d_stencil_rows`).
// Only a box much thinner than the cutoff, or a very large non-periodic extent
// with mixed periodicity, can need more. The stencil rows are then generated on
// the fly instead, without removing the cells that are out of reach.
#define VESIN_MAX_STENCIL_ROWS 16384

// Block size of `compute_cell_grid`. One thread per possible grid does the
// serial parts of picking the grid, and the whole block builds the stencil rows
// of all the grids together.
#define VESIN_GRID_PARAMS_BLOCK 256

// Block size for the two neighbor search kernels. These kernels put multiple
// threads on each point, organized according to their `row_lanes` and
// `point_lanes` arguments: the `row_lanes * point_lanes` threads of one point
// are split in `row_lanes` sub-groups, each visiting one row of the stencil at
// the time; and the `point_lanes` threads in a sub-group check consecutive
// candidates of this row together.
//
// The block size must be a multiple of 32 and the number of threads per point
// must divide 32, so that a group never straddles two warps.
#define VESIN_CELL_LIST_BLOCK 256

/// Everything `compute_cell_grid` depends on, used to skip it when nothing
/// changed since the last call. Stored in device memory.
struct VesinCudaCellGridKey {
    double box[9];
    /// extent of the bounding box along the non-periodic directions, zero for
    /// periodic ones
    double extent[3];
    double cutoff;
    uint64 n_points;
    uint64 max_cells;
    int32 periodic[3];
    int32 full_list;
    /// is this key set at all?
    int32 valid;
};

/// The grid and search stencil picked by `compute_cell_grid`
struct VesinCudaCellGridInfo {
    /// number of cells in each direction
    int32 n_cells[3];
    /// number of cells to search in each direction, i.e. the stencil covers
    /// offsets in `[-n_search, n_search]`
    int32 n_search[3];
    /// number of rows in the stencil
    int32 n_rows;
    /// Are the rows stored in `d_stencil_rows` (0), or should they be generated
    /// on the fly (1)? See `VESIN_MAX_STENCIL_ROWS`.
    int32 implicit_rows;
};

// First step of `compute_bounding_box`: per-block partial bounding boxes.
__global__ void compute_bounding_box(
    const double (*points)[3],
    size_t n_points,
    double cutoff,
    double* partials,
    double* face_distances,
    double* bounding_min
);

// Second step of `compute_bounding_box`: combine the partials bounding boxes
__global__ void reduce_bounding_box(
    const double* partials,
    size_t n_partials,
    double cutoff,
    double* face_distances,
    double* bounding_min
);

// Pick the cell grid and build the search stencil, as a list of rows `(dy, dz,
// dx_min, dx_max)` (four `int32` per row). This must run with a single block of
// `VESIN_GRID_PARAMS_BLOCK` threads.
__global__ void compute_cell_grid(
    const double box[3][3],
    const bool periodic[3],
    double cutoff,
    size_t n_points,
    size_t max_cells,
    bool full_list,
    VesinCudaCellGridKey* key,
    double* face_distances,
    VesinCudaCellGridInfo* grid_info,
    int32* stencil_rows
);

// Map particles to cells via fractional coords, record periodic wrap shifts
__global__ void assign_cell_indices(
    const double (*points)[3],
    size_t n_points,
    const double inv_box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* grid_info,
    const double* face_distances,
    const double* bounding_min,
    int32* cell_indices,
    int32* particle_shifts
);

// Count particles per cell (histogram)
__global__ void count_particles_per_cell(
    const int32* cell_indices,
    size_t n_points,
    int32* cell_counts
);

// Reorder particles by cell for coalesced access in neighbor search.
// Also computes wrapped positions (position - shift @ box) per sorted atom.
__global__ void scatter_particles(
    const double (*points)[3],
    size_t n_points,
    const int32* cell_indices,
    const int32* particle_shifts,
    const double box[3][3],
    int32* cell_offsets,
    double* wrapped_positions,
    int32* sorted_indices,
    int32* sorted_shifts,
    int32* sorted_cell_indices
);

// Two pass cell list, this is the first pass. This kernel search all neighbors,
// and count the number of neighbor per atom.
__global__ void count_neighbors_cell_list(
    int32 row_lanes,
    int32 point_lanes,
    const double* wrapped_positions,
    size_t n_points,
    const double box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* grid_info,
    const int32* stencil_rows,
    const int32* sorted_indices,
    const int32* sorted_shifts,
    const int32* sorted_cell_indices,
    const int32* cell_starts,
    double cutoff,
    bool full_list,
    int32 padded_to,
    int32* padding_overflow,
    int32* padding_max_neighbors,
    int32* counts
);

// Two pass cell list, this is the second pass. This kernel actually fills the
// output arrays, using pre-computed offsets to write to.
__global__ void fill_neighbors_cell_list(
    int32 row_lanes,
    int32 point_lanes,
    const double* wrapped_positions,
    size_t n_points,
    const double box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* grid_info,
    const int32* stencil_rows,
    const int32* sorted_indices,
    const int32* sorted_shifts,
    const int32* sorted_cell_indices,
    const int32* cell_starts,
    double cutoff,
    bool full_list,
    bool return_shifts,
    bool return_distances,
    bool return_vectors,
    int32 padded_to,
    const int32* write_offsets,
    size_t (*pair_indices)[2],
    int32 (*shifts_out)[3],
    double* distances,
    double (*vectors)[3]
);

// Alternative second pass, writing the pairs as candidates for the Verlet list
// (see kernels/verlet.cuh). The shifts of the pairs must have been checked with
// `pair_shift_bounds` first.
__global__ void fill_candidates_cell_list(
    int32 row_lanes,
    int32 point_lanes,
    const double* wrapped_positions,
    size_t n_points,
    const double box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* grid_info,
    const int32* stencil_rows,
    const int32* sorted_indices,
    const int32* sorted_shifts,
    const int32* sorted_cell_indices,
    const int32* cell_starts,
    double cutoff,
    bool full_list,
    const int32* write_offsets,
    int32* candidate_second,
    uint32* candidate_shifts
);

// Bounds on the periodic shifts of the pairs found by the neighbor search. The
// shift of a pair is `shift_i - shift_j + cell_shift`, where `shift_i` and
// `shift_j` wrap the points inside the cell grid (see `assign_cell_indices`),
// and `cell_shift` comes from the search stencil crossing the periodic
// boundaries. For each direction `d`, this computes
//
//   - bounds[d] = max_i(shift_i[d] - shift_0[d]),
//   - bounds[3 + d] = max_i(shift_0[d] - shift_i[d]),
//   - bounds[6 + d] = max(abs(cell_shift[d])),
//
// so that all the pairs shifts are at most `bounds[d] + bounds[3 + d] +
// bounds[6 + d]` in absolute value. `bounds` must be set to zero before
// launching this kernel.
__global__ void pair_shift_bounds(
    const int32* particle_shifts,
    size_t n_points,
    const bool periodic[3],
    const VesinCudaCellGridInfo* grid_info,
    int32* bounds
);

#endif // VESIN_CUDA_CELL_LIST_CUH
