#include <cassert>
#include <cstdint>
#include <iostream>

#include <algorithm>
#include <stdexcept>

#include <gpulite/gpulite.hpp>

#include "./cell_list.hpp"
#include "./extra_data.hpp"
#include "./neighbors.hpp"
#include "./padding.hpp"
#include "./scan.hpp"
#include "./verlet.hpp"

#include "kernels/verlet.cuh"

using namespace vesin::cuda;

#include "kernels/cell_list.cuh"
const uint8_t CUDA_CELL_LIST_HEX[] = {
#include "generated/kernels/cell_list.cu.inc"
};
static const char* CUDA_CELL_LIST_CODE = reinterpret_cast<const char*>(CUDA_CELL_LIST_HEX);

/// Compile (or fetch from cache) an NVRTC kernel from the embedded
/// kernels/cell_list.cu source:
///
///   auto* kernel = VESIN_CELL_LIST_KERNEL(factory, count_neighbors_cell_list);
#define VESIN_CELL_LIST_KERNEL(factory, name) \
    factory.create<decltype(name)>(#name, CUDA_CELL_LIST_CODE, "cell_list.cu", {"-std=c++17", "-default-device"})

// Hard upper bound on the number of cells, to keep the per-cell arrays (three
// `int32_t` each) at a sane size. This only kicks in for very large systems:
// the per-system budget below is normally the binding constraint.
static constexpr size_t DEFAULT_MAX_CELLS = 1 << 21;

// Upper bound on the number of cells per particle. This budget only matters for
// dilute systems, where the cell size picked by `compute_cell_grid` would
// create far more cells than particles and most of them would be empty.
static constexpr size_t MAX_CELLS_PER_PARTICLE = 2;

/// How the threads working on one point are organized in the neighbor search
/// kernels, see `VESIN_CELL_LIST_BLOCK` in kernels/cell_list.cuh. Both values
/// must be powers of two, with `row_lanes * point_lanes <= 32`.
struct SearchLayout {
    int32_t row_lanes;
    int32_t point_lanes;

    size_t points_per_block() const {
        return VESIN_CELL_LIST_BLOCK / static_cast<size_t>(row_lanes * point_lanes);
    }
};

/// Layout for `count_neighbors_cell_list`. Using more threads for each point
/// gives more work to the GPU for small systems, but each thread then does
/// more redundant work (computing the stencil rows), which is slower when there
/// are enough points to fill the GPU anyway.
static SearchLayout count_layout(size_t n_points, int32_t n_multiprocessors) {
    auto points_per_sm = static_cast<double>(n_points) / static_cast<double>(n_multiprocessors);

    auto layout = SearchLayout{2, 2};
    if (points_per_sm < 32) {
        layout = SearchLayout{8, 4};
    } else if (points_per_sm < 64) {
        layout = SearchLayout{4, 4};
    } else if (points_per_sm < 256) {
        layout = SearchLayout{4, 2};
    }

    return layout;
}

/// Layout for `fill_neighbors_cell_list`. This kernel spends most of its time
/// writing the pairs, and putting more threads on the candidates of each row
/// gives larger contiguous writes. Rows are longer when each point has more
/// neighbors.
static SearchLayout fill_layout(size_t n_points, size_t n_pairs, int32_t n_multiprocessors) {
    auto points_per_sm = static_cast<double>(n_points) / static_cast<double>(n_multiprocessors);
    auto pairs_per_point = static_cast<double>(n_pairs) / static_cast<double>(n_points);

    auto layout = SearchLayout{1, 8};
    if (points_per_sm < 64) {
        if (pairs_per_point < 400) {
            layout = SearchLayout{4, 8};
        } else {
            layout = SearchLayout{2, 16};
        }
    } else if (pairs_per_point > 400) {
        layout = SearchLayout{1, 16};
    }

    return layout;
}

/// Free the buffers owned directly by `cl`, i.e. everything but `cell_counts`
static void free_cell_list_buffers(CellListBuffersCUDA& cl) {
    try {
        GPULITE_CUDART_CALL(cudaFree(cl.d_cell_indices));
        GPULITE_CUDART_CALL(cudaFree(cl.d_particle_shifts));
        GPULITE_CUDART_CALL(cudaFree(cl.d_cell_offsets));
        GPULITE_CUDART_CALL(cudaFree(cl.d_wrapped_positions));
        GPULITE_CUDART_CALL(cudaFree(cl.d_sorted_indices));
        GPULITE_CUDART_CALL(cudaFree(cl.d_sorted_shifts));
        GPULITE_CUDART_CALL(cudaFree(cl.d_sorted_cell_indices));
        GPULITE_CUDART_CALL(cudaFree(cl.d_grid_key));
        GPULITE_CUDART_CALL(cudaFree(cl.d_grid_info));
        GPULITE_CUDART_CALL(cudaFree(cl.d_stencil_rows));
        GPULITE_CUDART_CALL(cudaFree(cl.d_face_distances));
        GPULITE_CUDART_CALL(cudaFree(cl.d_bounding_min));
        GPULITE_CUDART_CALL(cudaFree(cl.d_bbox_partials));
        GPULITE_CUDART_CALL(cudaFree(cl.d_shift_bounds));
    } catch (const std::runtime_error& e) {
        std::cerr << "Error freeing CUDA buffers: " << e.what() << std::endl;
    }
}

CellListBuffersCUDA::~CellListBuffersCUDA() {
    free_cell_list_buffers(*this);
}

CellListBuffersCUDA::CellListBuffersCUDA(CellListBuffersCUDA&& other) noexcept:
    CellListBuffersCUDA() {
    *this = std::move(other);
}

CellListBuffersCUDA& CellListBuffersCUDA::operator=(CellListBuffersCUDA&& other) noexcept {
    if (this != &other) {
        // This can not use the destructor, which would also destroy
        // `cell_counts` before moving into it
        free_cell_list_buffers(*this);

        this->points_capacity = other.points_capacity;
        other.points_capacity = 0;

        this->cells_capacity = other.cells_capacity;
        other.cells_capacity = 0;

        this->d_cell_indices = other.d_cell_indices;
        other.d_cell_indices = nullptr;

        this->d_particle_shifts = other.d_particle_shifts;
        other.d_particle_shifts = nullptr;

        this->cell_counts = std::move(other.cell_counts);

        this->d_cell_offsets = other.d_cell_offsets;
        other.d_cell_offsets = nullptr;

        this->d_wrapped_positions = other.d_wrapped_positions;
        other.d_wrapped_positions = nullptr;

        this->d_sorted_indices = other.d_sorted_indices;
        other.d_sorted_indices = nullptr;

        this->d_sorted_shifts = other.d_sorted_shifts;
        other.d_sorted_shifts = nullptr;

        this->d_sorted_cell_indices = other.d_sorted_cell_indices;
        other.d_sorted_cell_indices = nullptr;

        this->d_grid_key = other.d_grid_key;
        other.d_grid_key = nullptr;

        this->d_grid_info = other.d_grid_info;
        other.d_grid_info = nullptr;

        this->d_stencil_rows = other.d_stencil_rows;
        other.d_stencil_rows = nullptr;

        this->d_face_distances = other.d_face_distances;
        other.d_face_distances = nullptr;

        this->d_bounding_min = other.d_bounding_min;
        other.d_bounding_min = nullptr;

        this->d_bbox_partials = other.d_bbox_partials;
        other.d_bbox_partials = nullptr;

        this->d_shift_bounds = other.d_shift_bounds;
        other.d_shift_bounds = nullptr;
    }
    return *this;
}

void CellListBuffersCUDA::allocate(size_t n_points, size_t n_cells, cudaStream_t stream) {
    if (this->points_capacity < n_points) {
        // Free old point-related buffers
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_cell_indices, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_particle_shifts, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_wrapped_positions, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_sorted_indices, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_sorted_shifts, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_sorted_cell_indices, stream));

        // And allocate with the new capacity
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_cell_indices, sizeof(int32_t) * n_points, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_particle_shifts, sizeof(int32_t) * n_points * 3, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_wrapped_positions, sizeof(double) * n_points * 3, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_sorted_indices, sizeof(int32_t) * n_points, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_sorted_shifts, sizeof(int32_t) * n_points * 3, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_sorted_cell_indices, sizeof(int32_t) * n_points, stream));

        this->points_capacity = n_points;
    }

    this->cell_counts.allocate(n_cells, stream);
    if (this->cells_capacity < n_cells) {
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_cell_offsets, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_cell_offsets, sizeof(int32_t) * n_cells, stream));
        this->cells_capacity = n_cells;
    }

    // Allocate cell grid parameter buffers (fixed size, only once)
    if (this->d_grid_key == nullptr) {
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_grid_key, sizeof(VesinCudaCellGridKey), stream));
        // mark the key as invalid
        GPULITE_CUDART_CALL(cudaMemsetAsync(this->d_grid_key, 0, sizeof(VesinCudaCellGridKey), stream));

        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_grid_info, sizeof(VesinCudaCellGridInfo), stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_stencil_rows, sizeof(int32_t) * 4 * VESIN_MAX_STENCIL_ROWS, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_face_distances, sizeof(double) * 3, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_bounding_min, sizeof(double) * 3, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_bbox_partials, sizeof(double) * 6 * MAX_BOUNDING_BOX_BLOCKS, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_shift_bounds, sizeof(int32_t) * 9, stream));
    }
}

/// Build the cell list for the given points: pick the cell grid and the search
/// stencil, and sort the points by cell.
static void build_cell_list(
    gpulite::KernelFactory& factory,
    CudaNeighborListExtras* extras,
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    bool all_periodic
) {
    size_t max_cells = std::max(n_points * MAX_CELLS_PER_PARTICLE, static_cast<size_t>(1));
    max_cells = std::min(DEFAULT_MAX_CELLS, max_cells);

    // one more cell entry for the end of the last cell in `cell_counts.d_offsets`
    extras->cell_list.allocate(n_points, max_cells + 1, extras->stream);
    auto& cl = extras->cell_list;

    auto config = gpulite::LaunchConfig();
    config.stream = extras->stream;

    // The bounding box is only ever read for non-periodic directions, skip the
    // work if everything is periodic
    if (!all_periodic) {
        auto* bounding_kernel = VESIN_CELL_LIST_KERNEL(factory, compute_bounding_box);

        size_t bbox_blocks = std::min(
            std::max((n_points + VESIN_BOUNDING_BOX_BLOCK - 1) / VESIN_BOUNDING_BOX_BLOCK, static_cast<size_t>(1)),
            MAX_BOUNDING_BOX_BLOCKS
        );

        config.gridDim = dim3(bbox_blocks);
        config.blockDim = dim3(VESIN_BOUNDING_BOX_BLOCK);
        bounding_kernel->launch(
            config,
            d_points,
            n_points,
            options.cutoff,
            cl.d_bbox_partials,
            cl.d_face_distances,
            cl.d_bounding_min
        );

        // With a single block there is nothing to combine and the kernel above
        // already wrote the final answer.
        if (bbox_blocks > 1) {
            auto* reduce_kernel = VESIN_CELL_LIST_KERNEL(factory, reduce_bounding_box);

            config.gridDim = dim3(1);
            reduce_kernel->launch(
                config,
                cl.d_bbox_partials,
                bbox_blocks,
                options.cutoff,
                cl.d_face_distances,
                cl.d_bounding_min
            );
        }
    }

    auto* grid_kernel = VESIN_CELL_LIST_KERNEL(factory, compute_cell_grid);

    config.gridDim = dim3(1);
    config.blockDim = dim3(VESIN_GRID_PARAMS_BLOCK);
    grid_kernel->launch(
        config,
        d_box,
        d_periodic,
        options.cutoff,
        n_points,
        max_cells,
        options.full,
        cl.d_grid_key,
        cl.d_face_distances,
        cl.d_grid_info,
        cl.d_stencil_rows
    );

    // The scan below runs over `max_cells + 1` entries rather than the cells
    // actually in use, which avoids reading back the size of the grid. The
    // counts past the last actual cell stay zero, so they do not change the
    // result. The additional entry gives the end of the last cell.
    auto n_cell_entries = max_cells + 1;
    auto& cell_counts = cl.cell_counts;
    GPULITE_CUDART_CALL(cudaMemsetAsync(cell_counts.d_counts, 0, sizeof(int32_t) * n_cell_entries, extras->stream));

    size_t THREADS_PER_BLOCK = 256;
    size_t num_blocks_points = (n_points + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    config.gridDim = dim3(num_blocks_points);
    config.blockDim = dim3(THREADS_PER_BLOCK);
    auto* assign_kernel = VESIN_CELL_LIST_KERNEL(factory, assign_cell_indices);
    assign_kernel->launch(
        config,
        d_points,
        n_points,
        extras->d_inv_box,
        d_periodic,
        cl.d_grid_info,
        cl.d_face_distances,
        cl.d_bounding_min,
        cl.d_cell_indices,
        cl.d_particle_shifts
    );

    auto* count_kernel = VESIN_CELL_LIST_KERNEL(factory, count_particles_per_cell);
    count_kernel->launch(
        config,
        cl.d_cell_indices,
        n_points,
        cell_counts.d_counts
    );

    cell_counts.scan(factory, extras->stream, n_cell_entries, cell_counts.d_offsets);

    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        cl.d_cell_offsets, cell_counts.d_offsets,
        sizeof(int32_t) * max_cells, cudaMemcpyDeviceToDevice, extras->stream
    ));

    config.gridDim = dim3(num_blocks_points);
    config.blockDim = dim3(THREADS_PER_BLOCK);

    auto* scatter_kernel = VESIN_CELL_LIST_KERNEL(factory, scatter_particles);
    scatter_kernel->launch(
        config,
        d_points,
        n_points,
        cl.d_cell_indices,
        cl.d_particle_shifts,
        d_box,
        cl.d_cell_offsets,
        cl.d_wrapped_positions,
        cl.d_sorted_indices,
        cl.d_sorted_shifts,
        cl.d_sorted_cell_indices
    );
}

/// Count the pairs of each point after `build_cell_list()`, storing them in
/// `extras->pair_counts.d_counts`.
static void count_pairs(
    gpulite::KernelFactory& factory,
    CudaNeighborListExtras* extras,
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    int32_t n_multiprocessors
) {
    auto& cl = extras->cell_list;
    auto& counts = extras->pair_counts;
    counts.allocate(n_points, extras->stream);

    auto layout = count_layout(n_points, n_multiprocessors);
    auto* count_neighbors_kernel = VESIN_CELL_LIST_KERNEL(factory, count_neighbors_cell_list);

    auto config = gpulite::LaunchConfig();
    config.stream = extras->stream;
    config.gridDim = dim3((n_points + layout.points_per_block() - 1) / layout.points_per_block());
    config.blockDim = dim3(VESIN_CELL_LIST_BLOCK);

    count_neighbors_kernel->launch(
        config,
        layout.row_lanes,
        layout.point_lanes,
        cl.d_wrapped_positions,
        n_points,
        d_box,
        d_periodic,
        cl.d_grid_info,
        cl.d_stencil_rows,
        cl.d_sorted_indices,
        cl.d_sorted_shifts,
        cl.d_sorted_cell_indices,
        cl.cell_counts.d_offsets,
        options.cutoff,
        options.full,
        static_cast<int32_t>(options.padded_to),
        extras->d_padding_overflow,
        extras->d_padding_max_neighbors,
        counts.d_counts
    );
}

static int32_t multiprocessor_count(int32_t device_id) {
    int32_t n_multiprocessors = 0;
    GPULITE_CUDART_CALL(cudaDeviceGetAttribute(
        &n_multiprocessors, cudaDevAttrMultiProcessorCount, device_id
    ));
    return std::max(n_multiprocessors, 1);
}

void vesin::cuda::cell_list_neighbors(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    bool all_periodic,
    VesinNeighborList& neighbors
) {
    auto* extras = static_cast<CudaNeighborListExtras*>(neighbors.opaque);
    auto& factory = gpulite::KernelFactory::instance(neighbors.device.device_id);
    auto n_multiprocessors = multiprocessor_count(neighbors.device.device_id);

    build_cell_list(factory, extras, d_points, n_points, d_box, d_periodic, options, all_periodic);
    auto& cl = extras->cell_list;

    if (options.padded_to > 0) {
        vesin::cuda::reset_padding_overflow(neighbors);
    }
    count_pairs(factory, extras, n_points, d_box, d_periodic, options, n_multiprocessors);

    size_t n_pairs = 0;
    if (options.padded_to > 0) {
        // Each atom gets exactly `padded_to` slots in the output, there is no
        // need for the prefix sum. The slots not used by actual neighbors are
        // filled with padding in the second pass.
        vesin::cuda::check_padding_overflow(neighbors, n_points, options);
        n_pairs = n_points * options.padded_to;
    } else {
        auto& counts = extras->pair_counts;
        n_pairs = vesin::cuda::pairs_offsets(factory, extras->stream, counts, extras->pinned, n_points, counts.d_offsets);
    }

    // Allocate the output buffers. We ask for a little more than the number of
    // pairs we actually found, so that small step-to-step fluctuations don't
    // re-allocate all the buffers on every call.
    auto extra_pairs = std::min(n_pairs / 4, static_cast<size_t>(4096));
    vesin::cuda::allocate_output_buffers(neighbors, n_pairs, options, extra_pairs);

    auto layout = fill_layout(n_points, n_pairs, n_multiprocessors);
    auto* fill_neighbors_kernel = VESIN_CELL_LIST_KERNEL(factory, fill_neighbors_cell_list);

    auto config = gpulite::LaunchConfig();
    config.stream = extras->stream;
    config.gridDim = dim3((n_points + layout.points_per_block() - 1) / layout.points_per_block());
    config.blockDim = dim3(VESIN_CELL_LIST_BLOCK);
    fill_neighbors_kernel->launch(
        config,
        layout.row_lanes,
        layout.point_lanes,
        cl.d_wrapped_positions,
        n_points,
        d_box,
        d_periodic,
        cl.d_grid_info,
        cl.d_stencil_rows,
        cl.d_sorted_indices,
        cl.d_sorted_shifts,
        cl.d_sorted_cell_indices,
        cl.cell_counts.d_offsets,
        options.cutoff,
        options.full,
        options.return_shifts,
        options.return_distances,
        options.return_vectors,
        static_cast<int32_t>(options.padded_to),
        extras->pair_counts.d_offsets,
        neighbors.pairs,
        neighbors.shifts,
        neighbors.distances,
        neighbors.vectors
    );

    neighbors.length = n_pairs;
}

bool vesin::cuda::cell_list_candidates(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    bool all_periodic,
    VesinNeighborList& neighbors,
    VerletCandidatesCUDA& candidates
) {
    assert(options.padded_to == 0);

    auto* extras = static_cast<CudaNeighborListExtras*>(neighbors.opaque);
    auto& factory = gpulite::KernelFactory::instance(neighbors.device.device_id);
    auto n_multiprocessors = multiprocessor_count(neighbors.device.device_id);

    build_cell_list(factory, extras, d_points, n_points, d_box, d_periodic, options, all_periodic);
    auto& cl = extras->cell_list;

    // Check that all the shifts can be packed before searching for pairs. The
    // result is only read after counting the pairs, to avoid an additional
    // synchronization.
    GPULITE_CUDART_CALL(cudaMemsetAsync(cl.d_shift_bounds, 0, sizeof(int32_t) * 9, extras->stream));

    auto config = gpulite::LaunchConfig();
    config.stream = extras->stream;
    config.gridDim = dim3(std::min((n_points + 255) / 256, static_cast<size_t>(1024)));
    config.blockDim = dim3(256);

    auto* bounds_kernel = VESIN_CELL_LIST_KERNEL(factory, pair_shift_bounds);
    bounds_kernel->launch(
        config,
        cl.d_particle_shifts,
        n_points,
        d_periodic,
        cl.d_grid_info,
        cl.d_shift_bounds
    );
    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        extras->pinned->shift_bounds, cl.d_shift_bounds,
        sizeof(int32_t) * 9, cudaMemcpyDeviceToHost, extras->stream
    ));

    count_pairs(factory, extras, n_points, d_box, d_periodic, options, n_multiprocessors);

    candidates.allocate_points(n_points, extras->stream);
    auto n_candidates = vesin::cuda::pairs_offsets(
        factory, extras->stream, extras->pair_counts, extras->pinned, n_points, candidates.d_offsets
    );

    const auto* bounds = extras->pinned->shift_bounds;
    for (size_t d = 0; d < 3; d++) {
        // computed in 64-bit to avoid any overflow
        auto max_shift = static_cast<int64_t>(bounds[d])
                       + static_cast<int64_t>(bounds[3 + d])
                       + static_cast<int64_t>(bounds[6 + d]);
        if (max_shift > VESIN_MAX_PACKED_SHIFT) {
            candidates.length = 0;
            return false;
        }
    }

    candidates.allocate(n_candidates, extras->stream);
    candidates.length = n_candidates;

    auto layout = fill_layout(n_points, n_candidates, n_multiprocessors);
    auto* fill_kernel = VESIN_CELL_LIST_KERNEL(factory, fill_candidates_cell_list);

    config.gridDim = dim3((n_points + layout.points_per_block() - 1) / layout.points_per_block());
    config.blockDim = dim3(VESIN_CELL_LIST_BLOCK);
    fill_kernel->launch(
        config,
        layout.row_lanes,
        layout.point_lanes,
        cl.d_wrapped_positions,
        n_points,
        d_box,
        d_periodic,
        cl.d_grid_info,
        cl.d_stencil_rows,
        cl.d_sorted_indices,
        cl.d_sorted_shifts,
        cl.d_sorted_cell_indices,
        cl.cell_counts.d_offsets,
        options.cutoff,
        options.full,
        candidates.d_offsets,
        candidates.d_second,
        candidates.d_shifts
    );

    return true;
}
