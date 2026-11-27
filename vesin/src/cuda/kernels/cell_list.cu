#include "cell_list.cuh"
#include "geometry.cuh"
#include "verlet.cuh"

// Cell list neighbor finding: bin particles into cells, then search neighboring cells.
// Particles are sorted by cell for memory coalescing. Multiple threads per particle
// cooperate on neighbor search. Output buffering reduces atomic contention.

__device__ const double BOUNDING_BOX_MAX = 1e300;
__device__ const double BOUNDING_BOX_MIN = -1e300;

// Reduce `local_min` / `local_max` across the block, leaving the result in
// element 0 of the shared arrays. `blockDim.x` must be a power of two.
__device__ inline void reduce_bounding_box_block(
    double shared_min[3][VESIN_BOUNDING_BOX_BLOCK],
    double shared_max[3][VESIN_BOUNDING_BOX_BLOCK],
    const double local_min[3],
    const double local_max[3]
) {
    int32 tid = static_cast<int32>(threadIdx.x);
    for (int32 dim = 0; dim < 3; dim++) {
        shared_min[dim][tid] = local_min[dim];
        shared_max[dim][tid] = local_max[dim];
    }
    __syncthreads();

    for (int32 stride = static_cast<int32>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int32 dim = 0; dim < 3; dim++) {
                shared_min[dim][tid] = min(shared_min[dim][tid], shared_min[dim][tid + stride]);
                shared_max[dim][tid] = max(shared_max[dim][tid], shared_max[dim][tid + stride]);
            }
        }
        __syncthreads();
    }
}

// Turn a min/max corner into the outputs the cell list wants.
__device__ inline void write_bounding_box(
    const double* corner_min,
    const double* corner_max,
    double cutoff,
    double* __restrict__ face_distances,
    double* __restrict__ bounding_min
) {
    for (int32 dim = 0; dim < 3; dim++) {
        bounding_min[dim] = corner_min[dim];

        // Add 1% margin to bounding box size to ensure particles on the
        // edge are included in cells
        face_distances[dim] = (corner_max[dim] - corner_min[dim]) * 1.01;

        // make sure the distance is not zero, which happens if all points
        // are in the same plane in this direction. This is relative to the
        // cutoff to be independent of the unit of length, and small enough
        // that this direction always gets a single cell (we use at most 6
        // cells per cutoff).
        if (face_distances[dim] < 0.1 * cutoff) {
            face_distances[dim] = 0.1 * cutoff;
        }
    }
}

// First step of `compute_bounding_box`: per-block partial bounding boxes.
//
// When launched with a single block there is nothing left to combine, so it
// writes the final answer directly and the caller can skip the second step.
__global__ void compute_bounding_box(
    const double (*__restrict__ points)[3],
    size_t n_points,
    double cutoff,
    double* __restrict__ partials,
    double* __restrict__ face_distances,
    double* __restrict__ bounding_min
) {
    __shared__ double shared_min[3][VESIN_BOUNDING_BOX_BLOCK];
    __shared__ double shared_max[3][VESIN_BOUNDING_BOX_BLOCK];

    double local_min[3] = {BOUNDING_BOX_MAX, BOUNDING_BOX_MAX, BOUNDING_BOX_MAX};
    double local_max[3] = {BOUNDING_BOX_MIN, BOUNDING_BOX_MIN, BOUNDING_BOX_MIN};

    const auto* pos3 = reinterpret_cast<const double3*>(points);
    size_t start = blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = gridDim.x * blockDim.x;
    for (size_t idx = start; idx < n_points; idx += step) {
        double3 point = pos3[idx];
        local_min[0] = min(local_min[0], point.x);
        local_min[1] = min(local_min[1], point.y);
        local_min[2] = min(local_min[2], point.z);
        local_max[0] = max(local_max[0], point.x);
        local_max[1] = max(local_max[1], point.y);
        local_max[2] = max(local_max[2], point.z);
    }

    reduce_bounding_box_block(shared_min, shared_max, local_min, local_max);

    if (threadIdx.x != 0) {
        return;
    }

    double corner_min[3] = {shared_min[0][0], shared_min[1][0], shared_min[2][0]};
    double corner_max[3] = {shared_max[0][0], shared_max[1][0], shared_max[2][0]};

    if (gridDim.x == 1) {
        write_bounding_box(corner_min, corner_max, cutoff, face_distances, bounding_min);
    } else {
        auto* out = partials + blockIdx.x * 6;
        for (int32 dim = 0; dim < 3; dim++) {
            out[dim] = corner_min[dim];
            out[3 + dim] = corner_max[dim];
        }
    }
}

// Second step of `compute_bounding_box`: combine the partials bounding boxes.
// Launched with a single block; only needed when the first step used more than
// one block.
__global__ void reduce_bounding_box(
    const double* __restrict__ partials,
    size_t n_partials,
    double cutoff,
    double* __restrict__ face_distances,
    double* __restrict__ bounding_min
) {
    __shared__ double shared_min[3][VESIN_BOUNDING_BOX_BLOCK];
    __shared__ double shared_max[3][VESIN_BOUNDING_BOX_BLOCK];

    double local_min[3] = {BOUNDING_BOX_MAX, BOUNDING_BOX_MAX, BOUNDING_BOX_MAX};
    double local_max[3] = {BOUNDING_BOX_MIN, BOUNDING_BOX_MIN, BOUNDING_BOX_MIN};

    for (size_t i = threadIdx.x; i < n_partials; i += blockDim.x) {
        const auto* in = partials + i * 6;
        for (int32 dim = 0; dim < 3; dim++) {
            local_min[dim] = min(local_min[dim], in[dim]);
            local_max[dim] = max(local_max[dim], in[3 + dim]);
        }
    }

    reduce_bounding_box_block(shared_min, shared_max, local_min, local_max);

    if (threadIdx.x == 0) {
        double corner_min[3] = {shared_min[0][0], shared_min[1][0], shared_min[2][0]};
        double corner_max[3] = {shared_max[0][0], shared_max[1][0], shared_max[2][0]};
        write_bounding_box(corner_min, corner_max, cutoff, face_distances, bounding_min);
    }
}

// -------------------------------------------------------------------------- //
// Cell grid and search stencil
//
// Points are sorted by cell, with the cells in row-major order (x varies
// fastest). A run of consecutive cells along x is then also a contiguous range
// of sorted points, and the search stencil is stored as a list of rows: each
// row covers the offsets `(dx, dy, dz)` with `dx_min <= dx <= dx_max`, for a
// given `(dy, dz)`. Visiting a row around a cell is a scan over one contiguous
// range of points, or a few of them when the row wraps around the periodic
// boundaries. See `CellList` in cpu/cell_list.hpp for more details, this
// follows the same logic.
// -------------------------------------------------------------------------- //

// True when no point of the cell `(dx, dy, dz)` cells away can be within the
// cutoff of any point of the cell at the origin, so the whole cell can be
// skipped without looking at what is in it.
//
// Two points, one in each cell, are separated by `(delta + w) @ cell` for some
// `w` in `[-1, 1]^3`, so projecting on `v = delta @ cell` bounds their distance
// from below by
//
//     |v| - sum_d |cell_d . v| / |v|
//
// Writing `gap = |v|^2 - sum_d |cell_d . v|`, the cell is out of reach when
// `gap > 0 && gap^2 >= cutoff^2 * |v|^2`, which needs no square root. The cell
// itself (`v == 0`) always passes.
__device__ inline bool cell_offset_out_of_reach(
    const double3 cell_vectors[3],
    int32 dx,
    int32 dy,
    int32 dz,
    double cutoff2
) {
    const double3& a = cell_vectors[0];
    const double3& b = cell_vectors[1];
    const double3& c = cell_vectors[2];
    double3 v = make_double3(
        a.x * dx + b.x * dy + c.x * dz,
        a.y * dx + b.y * dy + c.y * dz,
        a.z * dx + b.z * dy + c.z * dz
    );

    double v2 = dot(v, v);
    double reach = abs(dot(a, v)) + abs(dot(b, v)) + abs(dot(c, v));
    double gap = v2 - reach;

    return gap > 0.0 && gap * gap >= cutoff2 * v2;
}

// Shrink `n_cells` until the three dimensions multiply to `max_cells` or less.
__device__ inline void fit_cells_in_budget(double n_cells[3], double max_cells) {
    double total = n_cells[0] * n_cells[1] * n_cells[2];
    if (total <= max_cells) {
        return;
    }

    // Scale all three at once to get close in one step,
    double ratio = cbrt(max_cells / total);
    for (int32 dim = 0; dim < 3; dim++) {
        n_cells[dim] = max(1.0, floor(n_cells[dim] * ratio));
    }
    total = n_cells[0] * n_cells[1] * n_cells[2];

    // then walk the largest dimension down, since rounding each dimension
    // separately can leave the product just above the budget.
    while (total > max_cells) {
        int32 largest = 0;
        if (n_cells[1] > n_cells[largest]) {
            largest = 1;
        }
        if (n_cells[2] > n_cells[largest]) {
            largest = 2;
        }

        if (n_cells[largest] <= 1.0) {
            break;
        }

        n_cells[largest] -= 1.0;
        total = n_cells[0] * n_cells[1] * n_cells[2];
    }
}

// Division rounding towards negative infinity, for `b > 0`
__device__ inline int32 floor_div(int32 a, int32 b) {
    int32 quotient = a / b;
    if (a % b < 0) {
        quotient -= 1;
    }
    return quotient;
}

// One possible cell grid, as considered by `compute_cell_grid`
struct GridCandidate {
    int32 n_cells[3];
    int32 n_search[3];
    // Cartesian vector spanning one cell along each grid direction
    double3 cell_vectors[3];
    // Can we use `cell_offset_out_of_reach` with `cell_vectors`?
    bool can_prune;
};

// The stencil rows are picked among the "candidate rows": all the `(dy, dz)` in
// `[-n_search_y, n_search_y] x [-n_search_z, n_search_z]`, with `dy` varying
// fastest. For a half list, only one of `{offset, -offset}` is kept, the one
// whose last non-zero component is positive in `(x, y, z)` order. Rows with
// `dz > 0` or `dz == 0 && dy > 0` are kept entirely, and the row `dy == dz ==
// 0` only for `dx >= 0` (the cell itself is visited starting after the current
// point). With the ordering above, these are all the candidate rows starting
// at `(dy, dz) = (0, 0)`.
//
// This uses the same convention as `make_grid()` in cpu/cell_list.cpp.
__device__ inline int64 first_candidate_row(const int32 n_search[3], bool full_list) {
    if (full_list) {
        return 0;
    }
    int64 n_y = 2 * static_cast<int64>(n_search[1]) + 1;
    return static_cast<int64>(n_search[2]) * n_y + n_search[1];
}

__device__ inline int64 end_candidate_rows(const int32 n_search[3]) {
    int64 n_y = 2 * static_cast<int64>(n_search[1]) + 1;
    int64 n_z = 2 * static_cast<int64>(n_search[2]) + 1;
    return n_y * n_z;
}

// Get the candidate row with the given index, i.e. the smallest range of `dx`
// containing all the cells in reach. Returns false if none of the cells of this
// row are in reach.
__device__ inline bool candidate_row(
    const GridCandidate& grid,
    int64 index,
    bool full_list,
    double cutoff2,
    int32 row[4]
) {
    int64 n_y = 2 * static_cast<int64>(grid.n_search[1]) + 1;
    int32 dy = static_cast<int32>(index % n_y) - grid.n_search[1];
    int32 dz = static_cast<int32>(index / n_y) - grid.n_search[2];

    int32 dx_min = -grid.n_search[0];
    int32 dx_max = grid.n_search[0];
    if (grid.can_prune) {
        while (dx_min <= dx_max && cell_offset_out_of_reach(grid.cell_vectors, dx_min, dy, dz, cutoff2)) {
            dx_min += 1;
        }

        if (dx_min > dx_max) {
            return false;
        }

        while (dx_max > dx_min && cell_offset_out_of_reach(grid.cell_vectors, dx_max, dy, dz, cutoff2)) {
            dx_max -= 1;
        }
    }

    if (!full_list && dy == 0 && dz == 0) {
        // the offset 0 is always in reach, so `dx_min <= 0 <= dx_max`
        dx_min = 0;
    }

    row[0] = dy;
    row[1] = dz;
    row[2] = dx_min;
    row[3] = dx_max;
    return true;
}

// Above this many evaluations of `cell_offset_out_of_reach` for a single grid,
// `compute_cell_grid` does not try to prune the stencil. This only happens for
// boxes much thinner than the cutoff, where the stencil is mostly made of
// periodic images anyway.
#define VESIN_MAX_PRUNING_CHECKS 4194304

// Most cells across one cutoff tried by `compute_cell_grid`, which also limits
// the size of the search stencil.
#define VESIN_MAX_CELLS_PER_CUTOFF 6

// Fill `candidate` with the grid for `cells_per_cutoff` cells across one
// cutoff. Returns the number of candidate rows for this grid.
__device__ inline int64 make_grid_candidate(
    GridCandidate& candidate,
    const double3 box_rows[3],
    const double face_distances[3],
    const bool periodic[3],
    int32 n_periodic,
    double cutoff,
    double max_cells,
    int32 cells_per_cutoff,
    bool full_list
) {
    double n_cells[3];
    for (int32 dim = 0; dim < 3; dim++) {
        // Refining a non-periodic direction under mixed periodicity buys
        // nothing: `n_search` there is widened below to cover the whole extent
        // regardless, so a finer grid sweeps the same points in more cells.
        int32 dim_cells_per_cutoff = cells_per_cutoff;
        if (n_periodic > 0 && n_periodic < 3 && !periodic[dim]) {
            dim_cells_per_cutoff = 1;
        }

        double count = floor(dim_cells_per_cutoff * face_distances[dim] / cutoff);
        n_cells[dim] = min(max(count, 1.0), max_cells);
    }

    fit_cells_in_budget(n_cells, max_cells);

    for (int32 dim = 0; dim < 3; dim++) {
        // `max_cells` is at most 2^21, so this fits in an `int32`
        candidate.n_cells[dim] = static_cast<int32>(n_cells[dim]);

        // number of cells to search in each direction to make sure all
        // possible pairs below the cutoff are accounted for.
        double n_search = ceil(cutoff * n_cells[dim] / face_distances[dim]);
        // Clamp this to keep the integer arithmetic below from overflowing,
        // such a stencil can not be used anyway.
        candidate.n_search[dim] = static_cast<int32>(min(max(n_search, 1.0), 1e6));

        if (!periodic[dim]) {
            // A non-periodic direction never searches past its own extent, so
            // we can reduce the search size.
            int32 extent = candidate.n_cells[dim] - 1;
            candidate.n_search[dim] = (n_periodic > 0) ? extent : min(candidate.n_search[dim], extent);
        }
    }

    // Cells are only all the same parallelepiped when every direction wraps the
    // same way; under mixed periodicity the non-periodic directions are
    // searched to their full extent instead.
    candidate.can_prune = (n_periodic == 3 || n_periodic == 0);
    for (int32 dim = 0; dim < 3; dim++) {
        if (n_periodic == 3) {
            double scale = 1.0 / candidate.n_cells[dim];
            candidate.cell_vectors[dim] = make_double3(
                box_rows[dim].x * scale,
                box_rows[dim].y * scale,
                box_rows[dim].z * scale
            );
        } else {
            candidate.cell_vectors[dim] = make_double3(0.0, 0.0, 0.0);
        }
    }

    if (n_periodic == 0) {
        candidate.cell_vectors[0].x = face_distances[0] / candidate.n_cells[0];
        candidate.cell_vectors[1].y = face_distances[1] / candidate.n_cells[1];
        candidate.cell_vectors[2].z = face_distances[2] / candidate.n_cells[2];
    }

    auto n_rows = end_candidate_rows(candidate.n_search) - first_candidate_row(candidate.n_search, full_list);
    auto n_checks = n_rows * (2 * static_cast<int64>(candidate.n_search[0]) + 1);
    if (n_checks > VESIN_MAX_PRUNING_CHECKS) {
        candidate.can_prune = false;
    }

    return n_rows;
}

__device__ inline bool same_key(const VesinCudaCellGridKey& a, const VesinCudaCellGridKey& b) {
    for (int32 i = 0; i < 9; i++) {
        if (a.box[i] != b.box[i]) {
            return false;
        }
    }

    for (int32 i = 0; i < 3; i++) {
        if (a.extent[i] != b.extent[i] || a.periodic[i] != b.periodic[i]) {
            return false;
        }
    }

    return a.cutoff == b.cutoff
        && a.n_points == b.n_points
        && a.max_cells == b.max_cells
        && a.full_list == b.full_list;
}

__global__ void compute_cell_grid(
    const double box[3][3],
    const bool periodic[3],
    double cutoff,
    size_t n_points,
    size_t max_cells,
    bool full_list,
    VesinCudaCellGridKey* __restrict__ key,
    double* __restrict__ face_distances,
    VesinCudaCellGridInfo* __restrict__ grid_info,
    int32* __restrict__ stencil_rows
) {
    if (blockIdx.x != 0) {
        return;
    }

    // Values shared by the whole block. Each of these is written in one phase
    // of the kernel and read in later ones.
    __shared__ bool reuse_grid;
    __shared__ double3 box_rows[3];
    __shared__ double faces[3];
    __shared__ int32 n_periodic;

    // All the grids we consider, with `VESIN_MAX_CELLS_PER_CUTOFF` cells
    // across one cutoff or less, and the size of their stencil.
    __shared__ GridCandidate candidates[VESIN_MAX_CELLS_PER_CUTOFF];
    __shared__ int64 candidate_first_row[VESIN_MAX_CELLS_PER_CUTOFF];
    __shared__ int64 candidate_n_rows[VESIN_MAX_CELLS_PER_CUTOFF];
    __shared__ int32 stencil_n_rows[VESIN_MAX_CELLS_PER_CUTOFF];
    __shared__ uint64 stencil_width[VESIN_MAX_CELLS_PER_CUTOFF];
    // number of entries in `candidates` to actually consider
    __shared__ int32 n_candidates;

    __shared__ int32 best;
    __shared__ bool best_implicit;

    __shared__ int32 warp_totals[VESIN_GRID_PARAMS_BLOCK / 32];

    if (threadIdx.x == 0) {
        VesinCudaCellGridKey current = {};
        for (int32 i = 0; i < 3; i++) {
            for (int32 j = 0; j < 3; j++) {
                current.box[3 * i + j] = box[i][j];
            }
            current.periodic[i] = periodic[i] ? 1 : 0;
            // for non-periodic directions, this is the extent of the bounding
            // box computed by `compute_bounding_box`
            current.extent[i] = periodic[i] ? 0.0 : face_distances[i];
        }
        current.cutoff = cutoff;
        current.n_points = static_cast<uint64>(n_points);
        current.max_cells = static_cast<uint64>(max_cells);
        current.full_list = full_list ? 1 : 0;
        current.valid = 1;

        reuse_grid = key->valid == 1 && same_key(*key, current);
        if (!reuse_grid) {
            *key = current;
        }
    }
    __syncthreads();

    if (reuse_grid) {
        // nothing changed since the last call, `grid_info` and
        // `stencil_rows` are still valid
        return;
    }

    if (threadIdx.x == 0) {
        // Use the same regularized box as `analyze_box` in bruteforce.cu, which
        // also computes the inverse of this matrix used by `assign_cell_indices`.
        double3 rows[3] = {
            make_double3(box[0][0], box[0][1], box[0][2]),
            make_double3(box[1][0], box[1][1], box[1][2]),
            make_double3(box[2][0], box[2][1], box[2][2]),
        };
        regularize_box(rows, periodic);

        // For non-periodic directions, `face_distances` already contains the
        // bounding box extent (with 1% margin) computed by `compute_bounding_box`
        double distances[3];
        distances_between_faces(rows, distances);

        int32 periodic_count = 0;
        for (int32 d = 0; d < 3; d++) {
            if (periodic[d]) {
                face_distances[d] = distances[d];
                periodic_count += 1;
            }
            box_rows[d] = rows[d];
            faces[d] = face_distances[d];
        }
        n_periodic = periodic_count;
    }
    __syncthreads();

    // Pick how many cells to put across one cutoff.
    //
    // Cells one cutoff wide is the textbook choice, but then the search sweeps
    // a 3x3x3 block of them, i.e. (3 * cutoff)^3 of volume, where the cutoff
    // sphere only occupies (4 pi / 3) * cutoff^3 -- a factor of 6.4 more
    // candidate pairs than there are neighbors to find. Splitting each cutoff
    // into `k` cells brings the swept volume down towards the sphere, at the
    // price of visiting more rows of the stencil around every point. We try all
    // values of `k` up to `VESIN_MAX_CELLS_PER_CUTOFF`, and pick the cheapest
    // one according to a simple cost model: `row_cost` is the cost of visiting
    // one range of contiguous points, in units of the cost of checking one
    // candidate pair.
    //
    // This follows `pick_grid()` in cpu/cell_list.cpp, but builds all the
    // grids at once, since a single GPU thread is very slow.
    double cutoff2 = cutoff * cutoff;
    if (threadIdx.x < VESIN_MAX_CELLS_PER_CUTOFF) {
        auto i = static_cast<int32>(threadIdx.x);
        auto n_rows = make_grid_candidate(
            candidates[i],
            box_rows,
            faces,
            periodic,
            n_periodic,
            cutoff,
            static_cast<double>(max_cells),
            /*cells_per_cutoff=*/i + 1,
            full_list
        );
        candidate_first_row[i] = first_candidate_row(candidates[i].n_search, full_list);
        candidate_n_rows[i] = n_rows;
        stencil_n_rows[i] = 0;
        stencil_width[i] = 0;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // The grids get finer with `k`, and have more stencil rows. We can only
        // use the ones with few enough rows to store them.
        int32 count = 0;
        for (int32 i = 0; i < VESIN_MAX_CELLS_PER_CUTOFF; i++) {
            if (candidate_n_rows[i] > VESIN_MAX_STENCIL_ROWS) {
                break;
            }
            count += 1;
        }

        n_candidates = count;
        best = 0;
        // If even the first grid has too many rows, we'll generate them on the
        // fly instead
        best_implicit = (count == 0);
    }
    __syncthreads();

    // Look at all candidate rows of all the grids to get the size of their
    // stencil.
    int64 total_rows = 0;
    for (int32 i = 0; i < n_candidates; i++) {
        total_rows += candidate_n_rows[i];
    }

    for (int64 flat = threadIdx.x; flat < total_rows; flat += blockDim.x) {
        int32 i = 0;
        int64 index = flat;
        while (index >= candidate_n_rows[i]) {
            index -= candidate_n_rows[i];
            i += 1;
        }

        int32 row[4];
        if (candidate_row(candidates[i], candidate_first_row[i] + index, full_list, cutoff2, row)) {
            atomicAdd(&stencil_n_rows[i], 1);
            atomicAdd(&stencil_width[i], static_cast<uint64>(row[3] - row[2] + 1));
        }
    }
    __syncthreads();

    // Pick the cheapest grid. Like `pick_grid()` in cpu/cell_list.cpp, this
    // looks at all of them instead of stopping at the first one that is not
    // cheaper than the previous: for boxes not much larger than the cutoff,
    // rounding the number of cells can give the same grid for consecutive
    // values of `k`, and finer grids are still cheaper.
    if (threadIdx.x == 0 && n_candidates > 0) {
        double best_cost = 0.0;
        for (int32 i = 0; i < n_candidates; i++) {
            const auto& candidate = candidates[i];
            double total_cells = static_cast<double>(candidate.n_cells[0])
                               * static_cast<double>(candidate.n_cells[1])
                               * static_cast<double>(candidate.n_cells[2]);
            double points_per_cell = static_cast<double>(n_points) / total_cells;

            // A row crossing the periodic boundary along x is split in multiple
            // ranges of points, on average `(width - 1) / n_cells_x` more than
            // one.
            auto n_rows = static_cast<double>(stencil_n_rows[i]);
            auto width = static_cast<double>(stencil_width[i]);
            double segments = n_rows;
            if (periodic[0]) {
                segments += (width - n_rows) / static_cast<double>(candidate.n_cells[0]);
            }

            // Cost of visiting one row of the search stencil around one point
            // (i.e. one contiguous range of candidates), relative to the cost
            // of evaluating one candidate pair. Picked empirically with a sweep
            // over a few boxes and cutoffs, with `VESIN_MAX_CELLS_PER_CUTOFF=6`
            // and `VESIN_MAX_STENCIL_ROWS=16384`.
            static constexpr double ROW_VISIT_COST = 15.0;

            // strictly smaller, to prefer coarser grids when they cost the same
            double cost = width * points_per_cell + ROW_VISIT_COST * segments;
            if (i == 0 || cost < best_cost) {
                best_cost = cost;
                best = i;
            }
        }
    }
    __syncthreads();

    const auto& grid = candidates[best];
    if (threadIdx.x == 0) {
        for (int32 dim = 0; dim < 3; dim++) {
            grid_info->n_cells[dim] = grid.n_cells[dim];
            grid_info->n_search[dim] = grid.n_search[dim];
        }
        grid_info->implicit_rows = best_implicit ? 1 : 0;
    }

    int64 first = first_candidate_row(grid.n_search, full_list);
    int64 end = end_candidate_rows(grid.n_search);
    if (best_implicit) {
        if (threadIdx.x == 0) {
            grid_info->n_rows = static_cast<int32>(min(end - first, static_cast<int64>(0x7fffffff)));
        }
        return;
    }

    // Write the rows of the stencil, in the same order as the candidate rows.
    // This is a block-wide stream compaction.
    int32 lane = static_cast<int32>(threadIdx.x) % 32;
    int32 warp = static_cast<int32>(threadIdx.x) / 32;
    int32 n_warps = static_cast<int32>(blockDim.x) / 32;
    int32 written = 0;
    for (int64 start = first; start < end; start += blockDim.x) {
        int64 index = start + threadIdx.x;
        int32 row[4];
        bool keep = index < end && candidate_row(grid, index, full_list, cutoff2, row);

        uint32 ballot = __ballot_sync(0xffffffff, static_cast<int32>(keep));
        if (lane == 0) {
            warp_totals[warp] = __popc(ballot);
        }
        __syncthreads();

        int32 offset = written;
        int32 total = 0;
        for (int32 w = 0; w < n_warps; w++) {
            if (w < warp) {
                offset += warp_totals[w];
            }
            total += warp_totals[w];
        }
        offset += __popc(ballot & ((1U << lane) - 1U));

        if (keep) {
            auto* output = reinterpret_cast<int4*>(stencil_rows);
            output[offset] = make_int4(row[0], row[1], row[2], row[3]);
        }
        written += total;

        // make sure everyone read `warp_totals` before the next iteration
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        grid_info->n_rows = written;
    }
}

__global__ void assign_cell_indices(
    const double (*__restrict__ points)[3],
    size_t n_points,
    const double inv_box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* __restrict__ grid_info,
    const double* __restrict__ face_distances,
    const double* __restrict__ bounding_min,
    int32* __restrict__ cell_indices,
    int32* __restrict__ particle_shifts
) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) {
        return;
    }

    const int32* n_cells = grid_info->n_cells;

    // Vectorized position load
    const auto* pos3 = reinterpret_cast<const double3*>(points);
    double3 pos = pos3[i];

    // frac = pos @ inv_box (inv_box stored row-major)
    double frac[3];
    frac[0] = pos.x * inv_box[0][0] + pos.y * inv_box[1][0] + pos.z * inv_box[2][0];
    frac[1] = pos.x * inv_box[0][1] + pos.y * inv_box[1][1] + pos.z * inv_box[2][1];
    frac[2] = pos.x * inv_box[0][2] + pos.y * inv_box[1][2] + pos.z * inv_box[2][2];

    double pos_arr[3] = {pos.x, pos.y, pos.z};

    // For non-periodic dimensions, compute fractional coordinates using the
    // bounding box instead of the box matrix inverse
    for (int32 d = 0; d < 3; d++) {
        if (!periodic[d]) {
            frac[d] = (pos_arr[d] - bounding_min[d]) / face_distances[d];
        }
    }

    int32 cell_idx[3];
    int32 shift[3];

    for (int32 d = 0; d < 3; d++) {
        // Use divmod for both periodic and non-periodic dimensions.
        // For non-periodic dimensions, the fractional coordinates should be
        // in [0, 1) due to the bounding box margin, so shift will be 0.
        shift[d] = static_cast<int32>(floor(frac[d]));
        frac[d] -= shift[d];

        cell_idx[d] = static_cast<int32>(frac[d] * n_cells[d]);
        cell_idx[d] = max(0, min(n_cells[d] - 1, cell_idx[d]));
    }

    cell_indices[i] = cell_idx[0] + cell_idx[1] * n_cells[0] + cell_idx[2] * n_cells[0] * n_cells[1];
    particle_shifts[i * 3 + 0] = shift[0];
    particle_shifts[i * 3 + 1] = shift[1];
    particle_shifts[i * 3 + 2] = shift[2];
}

__global__ void count_particles_per_cell(
    const int32* __restrict__ cell_indices,
    size_t n_points,
    int32* __restrict__ cell_counts
) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) {
        return;
    }
    atomicAdd(&cell_counts[cell_indices[i]], 1);
}

__global__ void scatter_particles(
    const double (*__restrict__ points)[3],
    size_t n_points,
    const int32* __restrict__ cell_indices,
    const int32* __restrict__ particle_shifts,
    const double box[3][3],
    int32* __restrict__ cell_offsets,
    double* __restrict__ wrapped_positions,
    int32* __restrict__ sorted_indices,
    int32* __restrict__ sorted_shifts,
    int32* __restrict__ sorted_cell_indices
) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_points) {
        return;
    }

    int32 cell = cell_indices[i];
    int32 slot = atomicAdd(&cell_offsets[cell], 1);

    const auto* pos_in = reinterpret_cast<const double3*>(points);
    auto* wrapped_out = reinterpret_cast<double3*>(wrapped_positions);
    const double3 pos = pos_in[i];

    // Compute wrapped position: wrapped = pos - shift @ box
    int32 shift_x = particle_shifts[i * 3 + 0];
    int32 shift_y = particle_shifts[i * 3 + 1];
    int32 shift_z = particle_shifts[i * 3 + 2];
    const auto* box3 = reinterpret_cast<const double3*>(box);
    double3 box_a = box3[0];
    double3 box_b = box3[1];
    double3 box_c = box3[2];
    wrapped_out[slot] = make_double3(
        pos.x - (shift_x * box_a.x + shift_y * box_b.x + shift_z * box_c.x),
        pos.y - (shift_x * box_a.y + shift_y * box_b.y + shift_z * box_c.y),
        pos.z - (shift_x * box_a.z + shift_y * box_b.z + shift_z * box_c.z)
    );

    sorted_indices[slot] = static_cast<int32>(i);
    sorted_shifts[slot * 3 + 0] = shift_x;
    sorted_shifts[slot * 3 + 1] = shift_y;
    sorted_shifts[slot * 3 + 2] = shift_z;
    sorted_cell_indices[slot] = cell;
}

// -------------------------------------------------------------------------- //
// Two-pass count/fill neighbor search
//
// Pass 1 (count_neighbors_cell_list): counts the neighbors of each point and
//   writes d_counts[orig_i].
// Pass 2 (fill_neighbors_cell_list): same traversal, writes pairs/shifts/
//   distances/vectors at pre-computed offsets from write_offsets[orig_i].
//   When building the candidates of the Verlet list, this pass is replaced by
//   fill_candidates_cell_list.
//
// The output is naturally sorted by orig_i (the prefix sum assigns contiguous
// write slots per original atom), so no separate sort pass is needed.
// -------------------------------------------------------------------------- //

// Everything about the cell grid that is the same for every thread of a block.
// Loading it once into shared memory, instead of once per thread into
// registers, keeps this data out of the traversal's register budget. That
// budget is what decides how many blocks fit on an SM, and the traversal is
// large enough for it to bind on big systems.
struct SharedCellGrid {
    double3 box_a;
    double3 box_b;
    double3 box_c;

    int32 n_cells_x;
    int32 n_cells_y;
    int32 n_cells_z;

    int32 n_rows;

    // Only used with `implicit_rows`
    int32 first_row;
    int32 n_search_x;
    int32 n_search_y;
    int32 n_search_z;

    bool implicit_rows;

    bool pbc_x;
    bool pbc_y;
    bool pbc_z;
};

// Fill `grid` from the device buffers. Every thread of the block must call
// this, and a `__syncthreads()` must follow before `grid` is read.
__device__ inline void load_cell_grid(
    SharedCellGrid& grid,
    const double box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* __restrict__ grid_info,
    bool full_list
) {
    if (threadIdx.x != 0) {
        return;
    }

    const auto* box_d3 = reinterpret_cast<const double3*>(box);
    grid.box_a = box_d3[0];
    grid.box_b = box_d3[1];
    grid.box_c = box_d3[2];

    grid.n_cells_x = grid_info->n_cells[0];
    grid.n_cells_y = grid_info->n_cells[1];
    grid.n_cells_z = grid_info->n_cells[2];

    grid.n_rows = grid_info->n_rows;
    grid.implicit_rows = grid_info->implicit_rows != 0;

    grid.n_search_x = grid_info->n_search[0];
    grid.n_search_y = grid_info->n_search[1];
    grid.n_search_z = grid_info->n_search[2];
    grid.first_row = static_cast<int32>(first_candidate_row(grid_info->n_search, full_list));

    grid.pbc_x = periodic[0];
    grid.pbc_y = periodic[1];
    grid.pbc_z = periodic[2];
}

// Get the row `r` of the search stencil, as `(dy, dz, dx_min, dx_max)`
__device__ inline int4 stencil_row(
    const SharedCellGrid& grid,
    const int32* __restrict__ stencil_rows,
    int32 r,
    bool full_list
) {
    if (!grid.implicit_rows) {
        return __ldg(reinterpret_cast<const int4*>(stencil_rows) + r);
    }

    // see `candidate_row`, without the pruning
    int32 index = grid.first_row + r;
    int32 n_y = 2 * grid.n_search_y + 1;
    int32 dy = index % n_y - grid.n_search_y;
    int32 dz = index / n_y - grid.n_search_z;
    int32 dx_min = (!full_list && dy == 0 && dz == 0) ? 0 : -grid.n_search_x;
    return make_int4(dy, dz, dx_min, grid.n_search_x);
}

// Shared neighbor traversal logic. `row_lanes * point_lanes` threads cooperate
// on the sorted position `sorted_i`. They are split in `row_lanes` sub-groups,
// each visiting a strided subset of the stencil rows; and the `point_lanes`
// threads of a sub-group check consecutive candidates in each row together.
//
// `emit(pass, sorted_j, cell_shift_x, cell_shift_y, cell_shift_z, vector,
// distance2)` is called for all candidates, by all the threads of a sub-group
// at the same time. `pass` indicates whether the candidate is actually a
// neighbor, the other arguments are only meaningful if `pass` is true.
template <typename Emit>
__device__ inline void traverse_neighbors(
    int32 row_lanes,
    int32 point_lanes,
    int32 sorted_i,
    int32 thread_in_group,
    const double* __restrict__ wrapped_positions,
    const SharedCellGrid& grid,
    const int32* __restrict__ stencil_rows,
    const int32* __restrict__ sorted_cell_indices,
    const int32* __restrict__ cell_starts,
    double cutoff2,
    bool full_list,
    Emit&& emit
) {
    const auto* positions = reinterpret_cast<const double3*>(wrapped_positions);
    const double3 position_i = positions[sorted_i];

    const int32 n_cells_x = grid.n_cells_x;
    const int32 n_cells_y = grid.n_cells_y;
    const int32 n_cells_z = grid.n_cells_z;

    int32 cell_i = sorted_cell_indices[sorted_i];
    int32 cell_i_x = cell_i % n_cells_x;
    int32 cell_i_y = (cell_i / n_cells_x) % n_cells_y;
    int32 cell_i_z = cell_i / (n_cells_x * n_cells_y);

    const int32 row_lane = thread_in_group / point_lanes;
    const int32 point_lane = thread_in_group % point_lanes;

    for (int32 r = row_lane; r < grid.n_rows; r += row_lanes) {
        int4 row = stencil_row(grid, stencil_rows, r, full_list);
        int32 dy = row.x;
        int32 dz = row.y;

        int32 z = cell_i_z + dz;
        int32 shift_z = 0;
        if (z < 0 || z >= n_cells_z) {
            if (!grid.pbc_z) {
                continue;
            }
            shift_z = floor_div(z, n_cells_z);
            z -= shift_z * n_cells_z;
        }

        int32 y = cell_i_y + dy;
        int32 shift_y = 0;
        if (y < 0 || y >= n_cells_y) {
            if (!grid.pbc_y) {
                continue;
            }
            shift_y = floor_div(y, n_cells_y);
            y -= shift_y * n_cells_y;
        }

        int32 row_start = (z * n_cells_y + y) * n_cells_x;
        double3 shift_yz = make_double3(
            grid.box_b.x * shift_y + grid.box_c.x * shift_z,
            grid.box_b.y * shift_y + grid.box_c.y * shift_z,
            grid.box_b.z * shift_y + grid.box_c.z * shift_z
        );

        int32 x_min = cell_i_x + row.z;
        int32 x_max = cell_i_x + row.w;
        if (!grid.pbc_x) {
            x_min = max(x_min, 0);
            x_max = min(x_max, n_cells_x - 1);
        }

        // split the range of cells along x at the periodic boundaries
        int32 x = x_min;
        while (x <= x_max) {
            int32 shift_x = 0;
            int32 first = x;
            if (x < 0 || x >= n_cells_x) {
                // this can only happen for periodic boxes
                shift_x = floor_div(x, n_cells_x);
                first = x - shift_x * n_cells_x;
            }
            int32 last = min(first + (x_max - x), n_cells_x - 1);
            x += last - first + 1;

            int32 begin = cell_starts[row_start + first];
            int32 end = cell_starts[row_start + last + 1];

            // The range containing the cell of the current point, without any
            // periodic shift: a full list skips the point itself, and a half
            // list only takes the points after it.
            bool contains_self = dy == 0 && dz == 0 && shift_x == 0 && first <= cell_i_x && cell_i_x <= last;
            int32 skip = -1;
            if (contains_self) {
                if (full_list) {
                    skip = sorted_i;
                } else {
                    begin = sorted_i + 1;
                }
            }

            if (begin >= end) {
                continue;
            }

            double3 shift = make_double3(
                grid.box_a.x * shift_x + shift_yz.x,
                grid.box_a.y * shift_x + shift_yz.y,
                grid.box_a.z * shift_x + shift_yz.z
            );

            for (int32 base = begin; base < end; base += point_lanes) {
                int32 sorted_j = base + point_lane;
                bool pass = false;
                double3 vector = make_double3(0.0, 0.0, 0.0);
                double distance2 = 0.0;
                if (sorted_j < end && sorted_j != skip) {
                    double3 position_j = positions[sorted_j];
                    vector = make_double3(
                        (position_j.x - position_i.x) + shift.x,
                        (position_j.y - position_i.y) + shift.y,
                        (position_j.z - position_i.z) + shift.z
                    );
                    distance2 = dot(vector, vector);
                    pass = distance2 < cutoff2;
                }

                emit(pass, sorted_j, shift_x, shift_y, shift_z, vector, distance2);
            }
        }
    }
}

// Which atom this thread helps with, and where it sits in its group.
struct ParticleGroup {
    int32 sorted_i;        // sorted position of the atom handled by the group
    int32 thread_in_group; // 0 <= thread_in_group < threads_per_point
    int32 slot;            // index of the group in the per-block shared arrays
};

// `threads_per_point` must divide 32, see `VESIN_CELL_LIST_BLOCK`.
__device__ inline ParticleGroup particle_group(int32 threads_per_point) {
    static_assert(VESIN_CELL_LIST_BLOCK % 32 == 0, "VESIN_CELL_LIST_BLOCK must be a multiple of 32");
    const int32 points_per_block = VESIN_CELL_LIST_BLOCK / threads_per_point;

    int32 lane = static_cast<int32>(threadIdx.x) % 32;
    int32 warp = static_cast<int32>(threadIdx.x) / 32;

    ParticleGroup group;
    group.thread_in_group = lane % threads_per_point;
    group.slot = warp * (32 / threads_per_point) + lane / threads_per_point;
    group.sorted_i = static_cast<int32>(blockIdx.x) * points_per_block + group.slot;

    return group;
}

// Pass 1: count neighbors per original atom.
__global__ void count_neighbors_cell_list(
    int32 row_lanes,
    int32 point_lanes,
    const double* __restrict__ wrapped_positions,
    size_t n_points,
    const double box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* __restrict__ grid_info,
    const int32* __restrict__ stencil_rows,
    const int32* __restrict__ sorted_indices,
    const int32* __restrict__ sorted_shifts,
    const int32* __restrict__ sorted_cell_indices,
    const int32* __restrict__ cell_starts,
    double cutoff,
    bool full_list,
    int32 padded_to,
    int32* __restrict__ padding_overflow,
    int32* __restrict__ padding_max_neighbors,
    int32* __restrict__ counts  // [n_points] output
) {
    const int32 threads_per_point = row_lanes * point_lanes;
    const int32 points_per_block = VESIN_CELL_LIST_BLOCK / threads_per_point;

    // sized for the most points per block, with one thread per point
    __shared__ int32 shared_counts[VESIN_CELL_LIST_BLOCK];
    __shared__ SharedCellGrid grid;

    auto group = particle_group(threads_per_point);
    bool active = static_cast<size_t>(group.sorted_i) < n_points;

    if (static_cast<int32>(threadIdx.x) < points_per_block) {
        shared_counts[threadIdx.x] = 0;
    }
    load_cell_grid(grid, box, periodic, grid_info, full_list);
    __syncthreads();

    // Threads past the end of the system still take part in the reduction and
    // the barriers below, they just contribute a count of zero.
    int32 count = 0;
    if (active) {
        traverse_neighbors(
            row_lanes,
            point_lanes,
            group.sorted_i,
            group.thread_in_group,
            wrapped_positions,
            grid,
            stencil_rows,
            sorted_cell_indices,
            cell_starts,
            cutoff * cutoff,
            full_list,
            [&](bool pass, int32, int32, int32, int32, double3, double) {
                count += pass ? 1 : 0;
            }
        );
    }

    if (count != 0) {
        atomicAdd(&shared_counts[group.slot], count);
    }
    __syncthreads();

    if (group.thread_in_group == 0 && active) {
        int32 point_i = sorted_indices[group.sorted_i];
        int32 point_count = shared_counts[group.slot];
        counts[point_i] = point_count;

        // Record the first point with too many neighbors, so the error message
        // does not depend on scheduling, and the largest number of neighbors
        if (padded_to > 0 && point_count > padded_to) {
            atomicMin(padding_overflow, point_i);
            atomicMax(padding_max_neighbors, point_count);
        }
    }
}

// Search the pairs of the point handled by `group`, and call `write(offset,
// sorted_j, cell_shift_x, cell_shift_y, cell_shift_z, vector, distance2)` for
// each of them. Each pair gets a different `offset`, handed out by
// `shared_cursor` (the write cursor of the group in shared memory), which must
// be initialized before calling this function. Once all the threads of the
// group are done, `shared_cursor` points just after the last pair.
template <typename Write>
__device__ inline void write_pairs(
    int32 row_lanes,
    int32 point_lanes,
    const ParticleGroup& group,
    int32* shared_cursor,
    const double* __restrict__ wrapped_positions,
    const SharedCellGrid& grid,
    const int32* __restrict__ stencil_rows,
    const int32* __restrict__ sorted_cell_indices,
    const int32* __restrict__ cell_starts,
    double cutoff2,
    bool full_list,
    Write&& write
) {
    // The threads of a sub-group (see `traverse_neighbors`) are consecutive
    // lanes of the same warp
    const int32 lane = static_cast<int32>(threadIdx.x) % 32;
    const int32 point_lane = group.thread_in_group % point_lanes;
    const int32 sub_group_first_lane = lane - point_lane;
    const uint32 sub_group_mask = (point_lanes == 32)
        ? 0xffffffffU
        : (((1U << (point_lanes % 32)) - 1U) << sub_group_first_lane);
    const uint32 lower_lanes_mask = (1U << lane) - 1U;

    traverse_neighbors(
        row_lanes,
        point_lanes,
        group.sorted_i,
        group.thread_in_group,
        wrapped_positions,
        grid,
        stencil_rows,
        sorted_cell_indices,
        cell_starts,
        cutoff2,
        full_list,
        [&](bool pass, int32 sorted_j, int32 cell_shift_x, int32 cell_shift_y, int32 cell_shift_z, double3 vector, double distance2) {
            // Reserve slots for all the pairs found by this sub-group with
            // a single atomic operation
            uint32 ballot = __ballot_sync(sub_group_mask, static_cast<int32>(pass));
            if (ballot == 0) {
                return;
            }

            int32 leader = __ffs(static_cast<int32>(ballot)) - 1;
            int32 offset = 0;
            if (lane == leader) {
                offset = atomicAdd(shared_cursor, __popc(ballot));
            }
            offset = __shfl_sync(sub_group_mask, offset, leader);

            if (!pass) {
                return;
            }
            offset += __popc(ballot & lower_lanes_mask);

            write(offset, sorted_j, cell_shift_x, cell_shift_y, cell_shift_z, vector, distance2);
        }
    );
}

// Pass 2: fill output arrays at pre-computed offsets.
__global__ void fill_neighbors_cell_list(
    int32 row_lanes,
    int32 point_lanes,
    const double* __restrict__ wrapped_positions,
    size_t n_points,
    const double box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* __restrict__ grid_info,
    const int32* __restrict__ stencil_rows,
    const int32* __restrict__ sorted_indices,
    const int32* __restrict__ sorted_shifts,
    const int32* __restrict__ sorted_cell_indices,
    const int32* __restrict__ cell_starts,
    double cutoff,
    bool full_list,
    bool return_shifts,
    bool return_distances,
    bool return_vectors,
    int32 padded_to,
    const int32* __restrict__ write_offsets,
    size_t (*pair_indices)[2],
    int32 (*shifts_out)[3],
    double* distances,
    double (*vectors)[3]
) {
    const int32 threads_per_point = row_lanes * point_lanes;

    // Write cursor for each group, so that the threads sharing an atom hand out
    // distinct slots inside that atom's [write_offsets[i], +count_i) range.
    // This is sized for the most points per block, with one thread per point.
    __shared__ int32 shared_cursors[VESIN_CELL_LIST_BLOCK];
    __shared__ SharedCellGrid grid;

    auto group = particle_group(threads_per_point);
    bool active = static_cast<size_t>(group.sorted_i) < n_points;

    int32 point_i = -1;
    int32 shift_i_x = 0;
    int32 shift_i_y = 0;
    int32 shift_i_z = 0;
    if (active) {
        point_i = sorted_indices[group.sorted_i];
        shift_i_x = sorted_shifts[group.sorted_i * 3 + 0];
        shift_i_y = sorted_shifts[group.sorted_i * 3 + 1];
        shift_i_z = sorted_shifts[group.sorted_i * 3 + 2];
    }

    if (group.thread_in_group == 0 && active) {
        if (padded_to > 0) {
            // With padding, each atom owns exactly `padded_to` slots
            shared_cursors[group.slot] = point_i * padded_to;
        } else {
            shared_cursors[group.slot] = write_offsets[point_i];
        }
    }
    load_cell_grid(grid, box, periodic, grid_info, full_list);
    __syncthreads();

    // Threads past the end of the system can not return early, since they
    // still need to reach the barrier below when padding.
    if (active) {
        write_pairs(
            row_lanes,
            point_lanes,
            group,
            &shared_cursors[group.slot],
            wrapped_positions,
            grid,
            stencil_rows,
            sorted_cell_indices,
            cell_starts,
            cutoff * cutoff,
            full_list,
            [&](int32 offset, int32 sorted_j, int32 cell_shift_x, int32 cell_shift_y, int32 cell_shift_z, double3 vector, double distance2) {
                int32 point_j = sorted_indices[sorted_j];
                pair_indices[offset][0] = point_i;
                pair_indices[offset][1] = point_j;
                if (return_shifts) {
                    shifts_out[offset][0] = shift_i_x - sorted_shifts[sorted_j * 3 + 0] + cell_shift_x;
                    shifts_out[offset][1] = shift_i_y - sorted_shifts[sorted_j * 3 + 1] + cell_shift_y;
                    shifts_out[offset][2] = shift_i_z - sorted_shifts[sorted_j * 3 + 2] + cell_shift_z;
                }
                if (return_distances) {
                    distances[offset] = sqrt(distance2);
                }
                if (return_vectors) {
                    vectors[offset][0] = vector.x;
                    vectors[offset][1] = vector.y;
                    vectors[offset][2] = vector.z;
                }
            }
        );
    }

    if (padded_to > 0) {
        // `padded_to` is the same for the whole block, so all threads reach
        // this barrier. After it, the cursor of each group points just after
        // the last actual neighbor of its atom.
        __syncthreads();

        if (active) {
            int32 end = (point_i + 1) * padded_to;
            int32 start = shared_cursors[group.slot] + group.thread_in_group;
            for (int32 offset = start; offset < end; offset += threads_per_point) {
                pair_indices[offset][0] = point_i;
                pair_indices[offset][1] = static_cast<size_t>(-1);
                if (return_shifts) {
                    shifts_out[offset][0] = 0;
                    shifts_out[offset][1] = 0;
                    shifts_out[offset][2] = 0;
                }
                if (return_distances) {
                    distances[offset] = 0.0;
                }
                if (return_vectors) {
                    vectors[offset][0] = 0.0;
                    vectors[offset][1] = 0.0;
                    vectors[offset][2] = 0.0;
                }
            }
        }
    }
}

// Same as `fill_neighbors_cell_list`, but writing the pairs as Verlet list
// candidates (see kernels/verlet.cuh).
__global__ void fill_candidates_cell_list(
    int32 row_lanes,
    int32 point_lanes,
    const double* __restrict__ wrapped_positions,
    size_t n_points,
    const double box[3][3],
    const bool periodic[3],
    const VesinCudaCellGridInfo* __restrict__ grid_info,
    const int32* __restrict__ stencil_rows,
    const int32* __restrict__ sorted_indices,
    const int32* __restrict__ sorted_shifts,
    const int32* __restrict__ sorted_cell_indices,
    const int32* __restrict__ cell_starts,
    double cutoff,
    bool full_list,
    const int32* __restrict__ write_offsets,
    int32* __restrict__ candidate_second,
    uint32* __restrict__ candidate_shifts
) {
    const int32 threads_per_point = row_lanes * point_lanes;

    // see `fill_neighbors_cell_list`
    __shared__ int32 shared_cursors[VESIN_CELL_LIST_BLOCK];
    __shared__ SharedCellGrid grid;

    auto group = particle_group(threads_per_point);
    bool active = static_cast<size_t>(group.sorted_i) < n_points;

    int32 shift_i_x = 0;
    int32 shift_i_y = 0;
    int32 shift_i_z = 0;
    if (active) {
        shift_i_x = sorted_shifts[group.sorted_i * 3 + 0];
        shift_i_y = sorted_shifts[group.sorted_i * 3 + 1];
        shift_i_z = sorted_shifts[group.sorted_i * 3 + 2];

        if (group.thread_in_group == 0) {
            shared_cursors[group.slot] = write_offsets[sorted_indices[group.sorted_i]];
        }
    }
    load_cell_grid(grid, box, periodic, grid_info, full_list);
    __syncthreads();

    if (!active) {
        return;
    }

    write_pairs(
        row_lanes,
        point_lanes,
        group,
        &shared_cursors[group.slot],
        wrapped_positions,
        grid,
        stencil_rows,
        sorted_cell_indices,
        cell_starts,
        cutoff * cutoff,
        full_list,
        [&](int32 offset, int32 sorted_j, int32 cell_shift_x, int32 cell_shift_y, int32 cell_shift_z, double3, double) {
            // `pair_shift_bounds` checked that all the shifts can be packed
            // before searching for pairs
            candidate_second[offset] = sorted_indices[sorted_j];
            candidate_shifts[offset] = pack_shift(
                shift_i_x - sorted_shifts[sorted_j * 3 + 0] + cell_shift_x,
                shift_i_y - sorted_shifts[sorted_j * 3 + 1] + cell_shift_y,
                shift_i_z - sorted_shifts[sorted_j * 3 + 2] + cell_shift_z
            );
        }
    );
}

__global__ void pair_shift_bounds(
    const int32* __restrict__ particle_shifts,
    size_t n_points,
    const bool periodic[3],
    const VesinCudaCellGridInfo* __restrict__ grid_info,
    int32* __restrict__ bounds
) {
    __shared__ int32 shared_bounds[6];
    if (threadIdx.x < 6) {
        shared_bounds[threadIdx.x] = 0;
    }
    __syncthreads();

    // Take the shifts relative to the one of the first point, so that zero is
    // always a valid starting value for both the largest and smallest shifts.
    const int32 reference[3] = {particle_shifts[0], particle_shifts[1], particle_shifts[2]};
    int32 local[6] = {0, 0, 0, 0, 0, 0};
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_points; i += gridDim.x * blockDim.x) {
        for (int32 d = 0; d < 3; d++) {
            int32 delta = particle_shifts[i * 3 + d] - reference[d];
            local[d] = max(local[d], delta);
            local[3 + d] = max(local[3 + d], -delta);
        }
    }

    for (int32 v = 0; v < 6; v++) {
        int32 value = local[v];
        for (int32 offset = 16; offset > 0; offset /= 2) {
            value = max(value, __shfl_xor_sync(0xffffffff, value, offset));
        }
        if (threadIdx.x % 32 == 0 && value != 0) {
            atomicMax(&shared_bounds[v], value);
        }
    }
    __syncthreads();

    if (threadIdx.x < 6 && shared_bounds[threadIdx.x] != 0) {
        atomicMax(&bounds[threadIdx.x], shared_bounds[threadIdx.x]);
    }

    if (blockIdx.x == 0 && threadIdx.x < 3) {
        // The stencil covers offsets in `[-n_search, n_search]` around all the
        // cells in `[0, n_cells - 1]`, so the most negative shift is
        // `floor(-n_search / n_cells)`, and the most positive one
        // `floor((n_cells - 1 + n_search) / n_cells)`. Both are
        // `ceil(n_search / n_cells)` in absolute value.
        int32 d = static_cast<int32>(threadIdx.x);
        if (periodic[d]) {
            int32 n_cells = grid_info->n_cells[d];
            int32 n_search = grid_info->n_search[d];
            bounds[6 + d] = (n_search + n_cells - 1) / n_cells;
        }
    }
}
