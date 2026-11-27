#include "verlet.cuh"

__global__ void check_verlet_displacements(
    const double (*__restrict__ points)[3],
    const double* __restrict__ ref_points,
    size_t n_points,
    double half_skin_sq,
    int32* rebuild_flag
) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;

    bool moved = false;
    if (i < n_points) {
        double dx = points[i][0] - ref_points[i * 3 + 0];
        double dy = points[i][1] - ref_points[i * 3 + 1];
        double dz = points[i][2] - ref_points[i * 3 + 2];
        moved = dx * dx + dy * dy + dz * dz > half_skin_sq;
    }

    // When all the points move, writing the flag from every thread is slow,
    // so only one thread per warp does it. All the threads write the same
    // value, so this does not need to be atomic.
    if (__any_sync(0xffffffff, moved) && threadIdx.x % 32 == 0) {
        *rebuild_flag = 1;
    }
}

// Which point this thread works on in the filter kernels, and its position in
// the group of `lanes` consecutive threads working on this point.
struct FilterGroup {
    size_t point;
    int32 lane;
};

__device__ inline FilterGroup filter_group(int32 lanes) {
    const auto points_per_block = static_cast<size_t>(VESIN_VERLET_FILTER_BLOCK / lanes);

    FilterGroup group;
    group.point = blockIdx.x * points_per_block + threadIdx.x / lanes;
    group.lane = static_cast<int32>(threadIdx.x) % lanes;
    return group;
}

// Call `callback(pass, j, packed_shift, vector, distance2)` for all the
// candidates of point `i`, `pass` indicating whether the candidate is within
// the cutoff. The `lanes` threads of the group check consecutive candidates
// together, and all call `callback` the same number of times; the other
// arguments are only meaningful if `pass` is true.
template <typename Callback>
__device__ inline void foreach_candidate(
    int32 lanes,
    const FilterGroup& group,
    const double (*__restrict__ points)[3],
    size_t n_points,
    const double box[3][3],
    const int32* __restrict__ candidate_offsets,
    int32 n_candidates,
    const int32* __restrict__ candidate_second,
    const uint32* __restrict__ candidate_shifts,
    double cutoff2,
    Callback&& callback
) {
    const auto* positions = reinterpret_cast<const double3*>(points);
    const auto* box3 = reinterpret_cast<const double3*>(box);
    const double3 box_a = box3[0];
    const double3 box_b = box3[1];
    const double3 box_c = box3[2];

    const auto i = group.point;
    const double3 position_i = positions[i];

    int32 begin = candidate_offsets[i];
    int32 end = (i + 1 < n_points) ? candidate_offsets[i + 1] : n_candidates;

    // consecutive candidates often share the same shift, so we only compute
    // the cartesian shift vector when it changes
    uint32 last_packed = pack_shift(0, 0, 0);
    double3 shift = make_double3(0.0, 0.0, 0.0);

    for (int32 base = begin; base < end; base += lanes) {
        int32 k = base + group.lane;

        bool pass = false;
        int32 j = -1;
        uint32 packed = 0;
        double3 vector = make_double3(0.0, 0.0, 0.0);
        double distance2 = 0.0;
        if (k < end) {
            packed = candidate_shifts[k];
            if (packed != last_packed) {
                last_packed = packed;
                int32 sx = 0;
                int32 sy = 0;
                int32 sz = 0;
                unpack_shift(packed, sx, sy, sz);
                shift = make_double3(
                    sx * box_a.x + sy * box_b.x + sz * box_c.x,
                    sx * box_a.y + sy * box_b.y + sz * box_c.y,
                    sx * box_a.z + sy * box_b.z + sz * box_c.z
                );
            }

            j = candidate_second[k];
            const double3 position_j = positions[j];
            vector = make_double3(
                (position_j.x - position_i.x) + shift.x,
                (position_j.y - position_i.y) + shift.y,
                (position_j.z - position_i.z) + shift.z
            );
            distance2 = vector.x * vector.x + vector.y * vector.y + vector.z * vector.z;
            pass = distance2 < cutoff2;
        }

        callback(pass, j, packed, vector, distance2);
    }
}

__global__ void count_verlet_pairs(
    int32 lanes,
    const double (*__restrict__ points)[3],
    size_t n_points,
    const double box[3][3],
    const int32* __restrict__ candidate_offsets,
    int32 n_candidates,
    const int32* __restrict__ candidate_second,
    const uint32* __restrict__ candidate_shifts,
    double cutoff,
    int32 padded_to,
    int32* __restrict__ padding_overflow,
    int32* __restrict__ padding_max_neighbors,
    int32* __restrict__ counts
) {
    auto group = filter_group(lanes);
    bool active = group.point < n_points;

    // Threads past the end of the system still take part in the reduction
    // below, they just contribute a count of zero.
    int32 count = 0;
    if (active) {
        foreach_candidate(
            lanes,
            group,
            points,
            n_points,
            box,
            candidate_offsets,
            n_candidates,
            candidate_second,
            candidate_shifts,
            cutoff * cutoff,
            [&](bool pass, int32, uint32, double3, double) {
                count += pass ? 1 : 0;
            }
        );
    }

    // sum the counts of the group, which is made of consecutive lanes of a
    // single warp
    for (int32 offset = lanes / 2; offset > 0; offset /= 2) {
        count += __shfl_xor_sync(0xffffffff, count, offset);
    }

    if (group.lane == 0 && active) {
        auto point = static_cast<int32>(group.point);
        counts[point] = count;

        // Record the first point with too many neighbors, so the error message
        // does not depend on scheduling, and the largest number of neighbors
        if (padded_to > 0 && count > padded_to) {
            atomicMin(padding_overflow, point);
            atomicMax(padding_max_neighbors, count);
        }
    }
}

__global__ void fill_verlet_pairs(
    int32 lanes,
    const double (*__restrict__ points)[3],
    size_t n_points,
    const double box[3][3],
    const int32* __restrict__ candidate_offsets,
    int32 n_candidates,
    const int32* __restrict__ candidate_second,
    const uint32* __restrict__ candidate_shifts,
    double cutoff,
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
    auto group = filter_group(lanes);
    if (group.point >= n_points) {
        // all the threads of the group exit together
        return;
    }
    auto point = static_cast<int32>(group.point);

    // The threads of the group are consecutive lanes of the same warp
    const int32 lane = static_cast<int32>(threadIdx.x) % 32;
    const uint32 group_mask = (lanes == 32)
        ? 0xffffffffU
        : (((1U << (lanes % 32)) - 1U) << (lane - group.lane));
    const uint32 lower_lanes_mask = (1U << lane) - 1U;

    // The pairs of this point are written in the same order as the candidates,
    // starting at `cursor`.
    int32 cursor = (padded_to > 0) ? point * padded_to : write_offsets[point];
    foreach_candidate(
        lanes,
        group,
        points,
        n_points,
        box,
        candidate_offsets,
        n_candidates,
        candidate_second,
        candidate_shifts,
        cutoff * cutoff,
        [&](bool pass, int32 j, uint32 packed, double3 vector, double distance2) {
            uint32 ballot = __ballot_sync(group_mask, static_cast<int32>(pass));
            if (pass) {
                int32 offset = cursor + __popc(ballot & lower_lanes_mask);
                pair_indices[offset][0] = static_cast<size_t>(point);
                pair_indices[offset][1] = static_cast<size_t>(j);
                if (return_shifts) {
                    unpack_shift(packed, shifts_out[offset][0], shifts_out[offset][1], shifts_out[offset][2]);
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
            cursor += __popc(ballot);
        }
    );

    if (padded_to > 0) {
        int32 end = (point + 1) * padded_to;
        for (int32 offset = cursor + group.lane; offset < end; offset += lanes) {
            pair_indices[offset][0] = static_cast<size_t>(point);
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
