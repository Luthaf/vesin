#include "bruteforce.cuh"
#include "geometry.cuh"
#include "verlet.cuh"

__device__ inline size_t atomicAdd_size_t(size_t* address, size_t val) {
    return static_cast<size_t>(atomicAdd(
        reinterpret_cast<uint64*>(address),
        static_cast<uint64>(val)
    ));
}

// ============================================================================
// Brute force kernels
//
// One thread per pair of atoms, walking the periodic images of that pair.
// `analyze_box` below precomputes everything about the box these need: the
// inverse matrix used to wrap the pair vector, and how many images to walk.
// ============================================================================

// Walk every periodic image of every pair of atoms within `cutoff2`, calling
// `emit(i, j, shift, vector, dist2)` for each.
//
// `inv_box` is the *regularized* inverse from `analyze_box`: it only differs
// from the plain inverse along non-periodic directions, which never take a
// non-zero shift.
template <typename Emit>
__device__ inline void foreach_brute_force_images(
    const double (*__restrict__ points)[3],
    const double (*__restrict__ box)[3],
    const double (*__restrict__ inv_box)[3],
    const bool* __restrict__ periodic,
    const int32* __restrict__ n_search_in,
    double cutoff2,
    Emit&& emit
) {
    // One thread per pair `i <= j`, with `j` given by the grid row and `i` by
    // the thread within the row. The grid is the full `n_points x n_points`
    // square, so half of it is above the diagonal and leaves here. `j` is a grid
    // row so `j < n_points`, which means keeping `i <= j` also keeps `i` in
    // range without looking at `n_points` at all.
    //
    // The `i == j` threads are only useful when the box is smaller than twice
    // the cutoff, where an atom can be neighbor of its own periodic images.
    // They are one per row, so carrying them costs nothing worth branching over.
    size_t j = blockIdx.y;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i > j) {
        return;
    }

    const auto* pos3 = reinterpret_cast<const double3*>(points);
    double3 delta = pos3[j] - pos3[i];

    // Fractional coordinates `frac = delta @ inv_box`. `inv_box` is only needed
    // here: the loop below works in cartesian space.
    double3 frac = make_double3(
        delta.x * inv_box[0][0] + delta.y * inv_box[1][0] + delta.z * inv_box[2][0],
        delta.x * inv_box[0][1] + delta.y * inv_box[1][1] + delta.z * inv_box[2][1],
        delta.x * inv_box[0][2] + delta.y * inv_box[1][2] + delta.z * inv_box[2][2]
    );

    // Integer offset bringing `frac` into [-0.5, 0.5] along the periodic
    // directions. This is the minimum image convention when it applies, but the
    // loop below does not rely on it picking the closest image, only on the
    // resulting fractional coordinates being bounded by 0.5 -- see the bound on
    // `n_search` in `analyze_box`.
    int3 wrap = make_int3(
        periodic[0] ? static_cast<int32>(round(frac.x)) : 0,
        periodic[1] ? static_cast<int32>(round(frac.y)) : 0,
        periodic[2] ? static_cast<int32>(round(frac.z)) : 0
    );

    // Every image adds an integer combination of the box rows, so these stay
    // live for the whole loop. `box` is the box as the caller gave it, since
    // that is what the `shift` convention refers to.
    double3 box_rows[3] = {
        make_double3(box[0][0], box[0][1], box[0][2]),
        make_double3(box[1][0], box[1][1], box[1][2]),
        make_double3(box[2][0], box[2][1], box[2][2]),
    };
    int3 n_search = make_int3(n_search_in[0], n_search_in[1], n_search_in[2]);

    for (int32 sx = -n_search.x; sx <= n_search.x; sx++) {
        for (int32 sy = -n_search.y; sy <= n_search.y; sy++) {
            for (int32 sz = -n_search.z; sz <= n_search.z; sz++) {
                // shift convention: `vector = rj - ri + shift @ box`
                int3 shift = make_int3(sx - wrap.x, sy - wrap.y, sz - wrap.z);

                if (i == j) {
                    // `i <= j` can not pick a direction for a pair of an atom
                    // with its own periodic image, so keep only the image whose
                    // first non-zero shift component is positive. This also
                    // drops the zero shift, i.e. the atom paired with itself.
                    bool canonical = (shift.x > 0)
                        || (shift.x == 0 && shift.y > 0)
                        || (shift.x == 0 && shift.y == 0 && shift.z > 0);
                    if (!canonical) {
                        continue;
                    }
                }

                double3 vector = make_double3(
                    delta.x + shift.x * box_rows[0].x + shift.y * box_rows[1].x + shift.z * box_rows[2].x,
                    delta.y + shift.x * box_rows[0].y + shift.y * box_rows[1].y + shift.z * box_rows[2].y,
                    delta.z + shift.x * box_rows[0].z + shift.y * box_rows[1].z + shift.z * box_rows[2].z
                );

                double dist2 = dot(vector, vector);
                if (dist2 < cutoff2) {
                    emit(i, j, shift, vector, dist2);
                }
            }
        }
    }
}

__global__ void brute_force_half(
    const double (*__restrict__ points)[3],
    const double (*__restrict__ box)[3],
    const double (*__restrict__ inv_box)[3],
    const bool* __restrict__ periodic,
    const int32* __restrict__ n_search,
    double cutoff2,
    bool return_shifts,
    bool return_distances,
    bool return_vectors,
    size_t* length,
    size_t (*pair_indices)[2],
    int32 (*shifts)[3],
    double* distances,
    double (*vectors)[3],
    size_t max_pairs,
    int32* overflow_flag
) {
    foreach_brute_force_images(
        points,
        box,
        inv_box,
        periodic,
        n_search,
        cutoff2,
        [&](size_t i, size_t j, int3 shift, double3 vector, double dist2) {
            size_t idx = atomicAdd_size_t(length, 1UL);

            // Check if we are about to exceed max_pairs
            if (idx + 1 > max_pairs) {
                atomicExch(overflow_flag, 1);
                return;
            }

            pair_indices[idx][0] = i;
            pair_indices[idx][1] = j;
            if (return_shifts) {
                shifts[idx][0] = shift.x;
                shifts[idx][1] = shift.y;
                shifts[idx][2] = shift.z;
            }
            if (return_vectors) {
                vectors[idx][0] = vector.x;
                vectors[idx][1] = vector.y;
                vectors[idx][2] = vector.z;
            }
            if (return_distances) {
                distances[idx] = sqrt(dist2);
            }
        }
    );
}

// Write a single pair `(i, j)` at position `idx` in the outputs
__device__ inline void write_pair(
    size_t idx,
    size_t i,
    size_t j,
    int3 shift,
    double3 vector,
    double dist2,
    bool return_shifts,
    bool return_distances,
    bool return_vectors,
    size_t (*pair_indices)[2],
    int32 (*shifts)[3],
    double* distances,
    double (*vectors)[3]
) {
    pair_indices[idx][0] = i;
    pair_indices[idx][1] = j;
    if (return_shifts) {
        shifts[idx][0] = shift.x;
        shifts[idx][1] = shift.y;
        shifts[idx][2] = shift.z;
    }
    if (return_vectors) {
        vectors[idx][0] = vector.x;
        vectors[idx][1] = vector.y;
        vectors[idx][2] = vector.z;
    }
    if (return_distances) {
        distances[idx] = sqrt(dist2);
    }
}

__global__ void brute_force_full(
    const double (*__restrict__ points)[3],
    const double (*__restrict__ box)[3],
    const double (*__restrict__ inv_box)[3],
    const bool* __restrict__ periodic,
    const int32* __restrict__ n_search,
    double cutoff2,
    bool return_shifts,
    bool return_distances,
    bool return_vectors,
    size_t* length,
    size_t (*pair_indices)[2],
    int32 (*shifts)[3],
    double* distances,
    double (*vectors)[3],
    size_t max_pairs,
    int32* overflow_flag,
    int32 padded_to,
    int32* pairs_per_point
) {
    // One thread per unordered pair, writing out both (i, j) and (j, i)
    foreach_brute_force_images(
        points,
        box,
        inv_box,
        periodic,
        n_search,
        cutoff2,
        [&](size_t i, size_t j, int3 shift, double3 vector, double dist2) {
            if (padded_to > 0) {
                // Each point owns `padded_to` slots in the output. We keep
                // counting past the end to detect overflow in `pad_neighbors`,
                // but only write inside the slots of the point.
                int32 index_i = atomicAdd(&pairs_per_point[i], 1);
                if (index_i < padded_to) {
                    size_t idx = i * padded_to + index_i;
                    write_pair(idx, i, j, shift, vector, dist2, return_shifts, return_distances, return_vectors, pair_indices, shifts, distances, vectors);
                }

                int32 index_j = atomicAdd(&pairs_per_point[j], 1);
                if (index_j < padded_to) {
                    size_t idx = j * padded_to + index_j;
                    auto minus_shift = make_int3(-shift.x, -shift.y, -shift.z);
                    auto minus_vector = make_double3(-vector.x, -vector.y, -vector.z);
                    write_pair(idx, j, i, minus_shift, minus_vector, dist2, return_shifts, return_distances, return_vectors, pair_indices, shifts, distances, vectors);
                }
                return;
            }

            size_t idx = atomicAdd_size_t(length, 2UL);

            // Check if we are about to exceed max_pairs
            if (idx + 2 > max_pairs) {
                atomicExch(overflow_flag, 1);
                return;
            }

            pair_indices[idx][0] = i;
            pair_indices[idx][1] = j;
            pair_indices[idx + 1][0] = j;
            pair_indices[idx + 1][1] = i;

            if (return_shifts) {
                shifts[idx][0] = shift.x;
                shifts[idx][1] = shift.y;
                shifts[idx][2] = shift.z;
                shifts[idx + 1][0] = -shift.x;
                shifts[idx + 1][1] = -shift.y;
                shifts[idx + 1][2] = -shift.z;
            }
            if (return_vectors) {
                vectors[idx][0] = vector.x;
                vectors[idx][1] = vector.y;
                vectors[idx][2] = vector.z;
                vectors[idx + 1][0] = -vector.x;
                vectors[idx + 1][1] = -vector.y;
                vectors[idx + 1][2] = -vector.z;
            }
            if (return_distances) {
                double dist = sqrt(dist2);
                distances[idx] = dist;
                distances[idx + 1] = dist;
            }
        }
    );
}

__global__ void brute_force_count_candidates(
    const double (*__restrict__ points)[3],
    const double (*__restrict__ box)[3],
    const double (*__restrict__ inv_box)[3],
    const bool* __restrict__ periodic,
    const int32* __restrict__ n_search,
    double cutoff2,
    bool full_list,
    int32* __restrict__ counts,
    int32* __restrict__ overflow_flag
) {
    // All the images of this thread's pair are counted together, since they
    // go to the same points
    size_t pair_i = 0;
    int32 n_images = 0;
    bool overflow = false;
    foreach_brute_force_images(
        points,
        box,
        inv_box,
        periodic,
        n_search,
        cutoff2,
        [&](size_t i, size_t, int3 shift, double3, double) {
            pair_i = i;
            n_images += 1;
            overflow = overflow || !can_pack_shift(shift.x, shift.y, shift.z);
        }
    );

    if (overflow) {
        *overflow_flag = 1;
    }

    // Half lists store the pair with the first point `i <= j`
    if (n_images != 0) {
        atomicAdd(&counts[pair_i], n_images);
    }

    if (!full_list) {
        return;
    }

    // In full lists, the pair is also stored with `j` as the first point.
    // `j = blockIdx.y` is the same for the whole block, so we sum over the
    // block and use a single atomic instead of one per thread: these all
    // target the same address and would be serialized. Every thread of the
    // block gets here, including the ones `brute_force_images` skipped.
    __shared__ int32 block_images;
    if (threadIdx.x == 0) {
        block_images = 0;
    }
    __syncthreads();

    for (int32 offset = 16; offset > 0; offset /= 2) {
        n_images += __shfl_xor_sync(0xffffffff, n_images, offset);
    }
    if (threadIdx.x % 32 == 0 && n_images != 0) {
        atomicAdd(&block_images, n_images);
    }
    __syncthreads();

    if (threadIdx.x == 0 && block_images != 0) {
        atomicAdd(&counts[blockIdx.y], block_images);
    }
}

__global__ void fill_candidates_brute_force(
    const double (*__restrict__ points)[3],
    const double (*__restrict__ box)[3],
    const double (*__restrict__ inv_box)[3],
    const bool* __restrict__ periodic,
    const int32* __restrict__ n_search,
    double cutoff2,
    bool full_list,
    const int32* __restrict__ offsets,
    int32* __restrict__ cursors,
    int32* __restrict__ candidate_second,
    uint32* __restrict__ candidate_shifts
) {
    foreach_brute_force_images(
        points,
        box,
        inv_box,
        periodic,
        n_search,
        cutoff2,
        [&](size_t i, size_t j, int3 shift, double3, double) {
            // `brute_force_count_candidates` checked that all the shifts can
            // be packed
            int32 k = offsets[i] + atomicAdd(&cursors[i], 1);
            candidate_second[k] = static_cast<int32>(j);
            candidate_shifts[k] = pack_shift(shift.x, shift.y, shift.z);

            if (full_list) {
                k = offsets[j] + atomicAdd(&cursors[j], 1);
                candidate_second[k] = static_cast<int32>(i);
                candidate_shifts[k] = pack_shift(-shift.x, -shift.y, -shift.z);
            }
        }
    );
}

// Single-thread part of `analyze_box`, filling `rows` with the regularized box.
__device__ void analyze_box_single_thread(
    const double (*__restrict__ box)[3],
    const bool* __restrict__ periodic,
    double cutoff,
    double3 rows[3],
    bool* all_periodic,
    int32* n_search,
    double inv_box_out[3][3]
) {
    *all_periodic = periodic[0] && periodic[1] && periodic[2];

    rows[0] = make_double3(box[0][0], box[0][1], box[0][2]);
    rows[1] = make_double3(box[1][0], box[1][1], box[1][2]);
    rows[2] = make_double3(box[2][0], box[2][1], box[2][2]);
    regularize_box(rows, periodic);
    invert_matrix(rows, reinterpret_cast<double3*>(inv_box_out));

    double face_distances[3];
    distances_between_faces(rows, face_distances);

    // How many periodic images to walk along each direction.
    //
    // `brute_force_images` wraps the pair vector so that its fractional
    // coordinates are in [-0.5, 0.5], which puts the image at integer offset
    // `s` at least `(|s| - 0.5) * face_distance` away along the normal to the
    // other two box vectors. That is inside the cutoff only if
    // `|s| < cutoff / face_distance + 0.5`, hence the bound below.
    //
    // This is exactly 0 when `cutoff <= face_distance / 2`, i.e. whenever the
    // minimum image convention applies: the single wrapped image is then the
    // only one that can be in range, and the loop runs once.
    for (int32 d = 0; d < 3; d++) {
        if (!periodic[d]) {
            n_search[d] = 0;
            continue;
        }

        // `min`/`max` are `fmin`/`fmax`, so this also pins down a NaN coming
        // out of a box with a zero-length or parallel pair of periodic vectors.
        // Hitting `VESIN_MAX_N_SEARCH` is not a truncation: the caller is told
        // the box needs too many images before the kernels ever run, see the
        // comment on the constant.
        double shifts = ceil(cutoff / face_distances[d] + 0.5) - 1.0;
        n_search[d] = static_cast<int32>(min(max(shifts, 0.0), double(VESIN_MAX_N_SEARCH)));
    }
}

// The box is analyzed by a single thread: there are only 18 numbers to look at,
// and everything downstream needs the answer before it can start. The rest of
// the block then measures the volume taken by the points, see `points_volume`
// in bruteforce.cuh.
__global__ void analyze_box(
    const double (*__restrict__ box)[3],
    const bool* __restrict__ periodic,
    double cutoff,
    const double (*__restrict__ points)[3],
    size_t n_points,
    bool compute_volume,
    bool* all_periodic,
    int32* n_search,
    double inv_box_out[3][3],
    double* points_volume
) {
    // Shared with the whole block for the volume measurement below.
    __shared__ double3 rows[3];
    __shared__ double shared_min[3][VESIN_ANALYZE_BOX_BLOCK];
    __shared__ double shared_max[3][VESIN_ANALYZE_BOX_BLOCK];

    if (blockIdx.x != 0) {
        return;
    }

    if (threadIdx.x == 0) {
        analyze_box_single_thread(box, periodic, cutoff, rows, all_periodic, n_search, inv_box_out);
    }

    if (!compute_volume) {
        return;
    }
    __syncthreads();

    // Extent of the points along the non-periodic directions. After
    // `regularize_box`, the rows for these directions are unit vectors normal
    // to every other row, so this is measured along them.
    double local_min[3] = {1e300, 1e300, 1e300};
    double local_max[3] = {-1e300, -1e300, -1e300};
    const auto* pos3 = reinterpret_cast<const double3*>(points);
    for (size_t idx = threadIdx.x; idx < n_points; idx += blockDim.x) {
        double3 point = pos3[idx];
        for (int32 d = 0; d < 3; d++) {
            if (!periodic[d]) {
                double projection = dot(point, rows[d]);
                local_min[d] = min(local_min[d], projection);
                local_max[d] = max(local_max[d], projection);
            }
        }
    }

    auto tid = static_cast<int32>(threadIdx.x);
    for (int32 d = 0; d < 3; d++) {
        shared_min[d][tid] = local_min[d];
        shared_max[d][tid] = local_max[d];
    }
    __syncthreads();

    for (int32 stride = static_cast<int32>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int32 d = 0; d < 3; d++) {
                shared_min[d][tid] = min(shared_min[d][tid], shared_min[d][tid + stride]);
                shared_max[d][tid] = max(shared_max[d][tid], shared_max[d][tid + stride]);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        // The rows along non-periodic directions have unit length and are
        // normal to all the others, so scaling them by the extent of the points
        // scales the volume by the same factor. The extent is kept to at least
        // one cutoff, so a flat or linear system still gets a finite density.
        double volume = abs(dot(rows[0], cross(rows[1], rows[2])));
        for (int32 d = 0; d < 3; d++) {
            if (!periodic[d]) {
                volume *= max(shared_max[d][0] - shared_min[d][0], cutoff);
            }
        }
        *points_volume = volume;
    }
}
