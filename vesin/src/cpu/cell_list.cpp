#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <limits>
#include <tuple>

#include "../outputs.hpp"
#include "./cell_list.hpp"
#include "./prefix_sum.hpp"
#include "./threadpool.hpp"
#include "./verlet.hpp"

#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
#define VESIN_RESTRICT __restrict
#else
#define VESIN_RESTRICT
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define VESIN_HAS_RUNTIME_AVX2 1
#else
#define VESIN_HAS_RUNTIME_AVX2 0
#endif

using namespace vesin;
using namespace vesin::cpu;


/* ========================================================================== */
/*                     Distance loops over one segment                        */
/* ========================================================================== */

namespace {

#if VESIN_HAS_RUNTIME_AVX2
inline bool cpu_supports_avx2() {
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
}

// Branchless 4-lane AVX2 compaction lookup tables indexed by the 4-bit
// `_mm256_movemask_pd` result `m` in `[0, 15]`:
//   - `AVX2_POPCNT4[m]`: number of set bits in `m` (`0..4`).
//   - `AVX2_IDX_LUT[m]`: ascending positions `d` of set bits in `m`, padded
//     with `0` for unused trailing lanes.
//   - `AVX2_PERM_F64[m]`: 32-bit lane indices `[2*d, 2*d+1]` for `vpermd`
//     (`_mm256_permutevar8x32_epi32`) to pack passing `double` lanes into the
//     low slots of a 256-bit vector.
alignas(16) constexpr uint8_t AVX2_POPCNT4[16] = {
    0, 1, 1, 2, 1, 2, 2, 3,
    1, 2, 2, 3, 2, 3, 3, 4,
};

alignas(16) constexpr uint32_t AVX2_IDX_LUT[16][4] = {
    {0, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0},
    {2, 0, 0, 0}, {0, 2, 0, 0}, {1, 2, 0, 0}, {0, 1, 2, 0},
    {3, 0, 0, 0}, {0, 3, 0, 0}, {1, 3, 0, 0}, {0, 1, 3, 0},
    {2, 3, 0, 0}, {0, 2, 3, 0}, {1, 2, 3, 0}, {0, 1, 2, 3},
};

alignas(32) constexpr int32_t AVX2_PERM_F64[16][8] = {
    {0, 1, 0, 1, 0, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 0, 1},
    {2, 3, 0, 1, 0, 1, 0, 1}, {0, 1, 2, 3, 0, 1, 0, 1},
    {4, 5, 0, 1, 0, 1, 0, 1}, {0, 1, 4, 5, 0, 1, 0, 1},
    {2, 3, 4, 5, 0, 1, 0, 1}, {0, 1, 2, 3, 4, 5, 0, 1},
    {6, 7, 0, 1, 0, 1, 0, 1}, {0, 1, 6, 7, 0, 1, 0, 1},
    {2, 3, 6, 7, 0, 1, 0, 1}, {0, 1, 2, 3, 6, 7, 0, 1},
    {4, 5, 6, 7, 0, 1, 0, 1}, {0, 1, 4, 5, 6, 7, 0, 1},
    {2, 3, 4, 5, 6, 7, 0, 1}, {0, 1, 2, 3, 4, 5, 6, 7},
};
#endif

/// Everything the distance loops need to know about the current point and
/// segment. The vector between the current point `i` and a candidate `j` is
/// computed as `(r_j - r_i) + shift`, in this order to get the same rounding
/// everywhere.
struct PointInSegment {
    const double* VESIN_RESTRICT x;
    const double* VESIN_RESTRICT y;
    const double* VESIN_RESTRICT z;
    double xi;
    double yi;
    double zi;
    double shift_x;
    double shift_y;
    double shift_z;
    double cutoff2;
};

/// Number of candidates checked at once by `foreach_in_range`
constexpr size_t FILL_CHUNK = 128;

#if VESIN_HAS_RUNTIME_AVX2
/// AVX2 4-wide (2x unrolled) candidate counter preserving exact IEEE-754
/// `(r_j - r_i) + shift` operation order (no FMA). When `ZERO_SHIFT` is true,
/// skipping `+ 0.0` is bit-exact in round-to-nearest-even because `a - b` is
/// never `-0.0` for finite equal inputs.
template <bool ZERO_SHIFT>
__attribute__((target("avx2"), always_inline))
inline size_t count_in_range_avx2_impl(const PointInSegment& p, size_t begin, size_t end) {
    const double* VESIN_RESTRICT x = p.x;
    const double* VESIN_RESTRICT y = p.y;
    const double* VESIN_RESTRICT z = p.z;
    const __m256d vxi = _mm256_set1_pd(p.xi);
    const __m256d vyi = _mm256_set1_pd(p.yi);
    const __m256d vzi = _mm256_set1_pd(p.zi);
    const __m256d vsx = _mm256_set1_pd(p.shift_x);
    const __m256d vsy = _mm256_set1_pd(p.shift_y);
    const __m256d vsz = _mm256_set1_pd(p.shift_z);
    const __m256d vcut2 = _mm256_set1_pd(p.cutoff2);

    size_t count = 0;
    size_t j = begin;
    for (; j + 8 <= end; j += 8) {
        __m256d vx0 = _mm256_sub_pd(_mm256_loadu_pd(x + j), vxi);
        __m256d vy0 = _mm256_sub_pd(_mm256_loadu_pd(y + j), vyi);
        __m256d vz0 = _mm256_sub_pd(_mm256_loadu_pd(z + j), vzi);
        __m256d vx1 = _mm256_sub_pd(_mm256_loadu_pd(x + j + 4), vxi);
        __m256d vy1 = _mm256_sub_pd(_mm256_loadu_pd(y + j + 4), vyi);
        __m256d vz1 = _mm256_sub_pd(_mm256_loadu_pd(z + j + 4), vzi);
        if constexpr (!ZERO_SHIFT) {
            vx0 = _mm256_add_pd(vx0, vsx);
            vy0 = _mm256_add_pd(vy0, vsy);
            vz0 = _mm256_add_pd(vz0, vsz);
            vx1 = _mm256_add_pd(vx1, vsx);
            vy1 = _mm256_add_pd(vy1, vsy);
            vz1 = _mm256_add_pd(vz1, vsz);
        }
        __m256d d20 = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vx0, vx0), _mm256_mul_pd(vy0, vy0)),
            _mm256_mul_pd(vz0, vz0)
        );
        __m256d d21 = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vx1, vx1), _mm256_mul_pd(vy1, vy1)),
            _mm256_mul_pd(vz1, vz1)
        );
        auto m0 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_cmp_pd(d20, vcut2, _CMP_LT_OQ)));
        auto m1 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_cmp_pd(d21, vcut2, _CMP_LT_OQ)));
        count += static_cast<size_t>(AVX2_POPCNT4[m0]) + static_cast<size_t>(AVX2_POPCNT4[m1]);
    }
    for (; j + 4 <= end; j += 4) {
        __m256d vx0 = _mm256_sub_pd(_mm256_loadu_pd(x + j), vxi);
        __m256d vy0 = _mm256_sub_pd(_mm256_loadu_pd(y + j), vyi);
        __m256d vz0 = _mm256_sub_pd(_mm256_loadu_pd(z + j), vzi);
        if constexpr (!ZERO_SHIFT) {
            vx0 = _mm256_add_pd(vx0, vsx);
            vy0 = _mm256_add_pd(vy0, vsy);
            vz0 = _mm256_add_pd(vz0, vsz);
        }
        __m256d d20 = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vx0, vx0), _mm256_mul_pd(vy0, vy0)),
            _mm256_mul_pd(vz0, vz0)
        );
        auto m0 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_cmp_pd(d20, vcut2, _CMP_LT_OQ)));
        count += static_cast<size_t>(AVX2_POPCNT4[m0]);
    }
    for (; j < end; j++) {
        auto vx = x[j] - p.xi;
        auto vy = y[j] - p.yi;
        auto vz = z[j] - p.zi;
        if constexpr (!ZERO_SHIFT) {
            vx += p.shift_x;
            vy += p.shift_y;
            vz += p.shift_z;
        }
        auto distance2 = vx * vx + vy * vy + vz * vz;
        count += (distance2 < p.cutoff2) ? 1 : 0;
    }
    return count;
}

__attribute__((target("avx2"), always_inline))
inline size_t count_in_range_avx2_inline(const PointInSegment& p, size_t begin, size_t end) {
    if (p.shift_x == 0.0 && p.shift_y == 0.0 && p.shift_z == 0.0) {
        return count_in_range_avx2_impl<true>(p, begin, end);
    }
    return count_in_range_avx2_impl<false>(p, begin, end);
}

inline size_t segment_subranges(
    const CellSegment& segment,
    size_t sorted_i,
    bool full,
    size_t (&begins)[2],
    size_t (&ends)[2]
) {
    if (segment.contains_self) {
        size_t n = 0;
        if (full) {
            begins[n] = segment.begin;
            ends[n] = sorted_i;
            n += 1;
        }
        begins[n] = sorted_i + 1;
        ends[n] = segment.end;
        return n + 1;
    }
    begins[0] = segment.begin;
    ends[0] = segment.end;
    return 1;
}

/// Branchless AVX2 chunk filter writing passing relative offsets into
/// `passing_j` (capacity >= `FILL_CHUNK + 4`) and, when `NEED_D2` is true,
/// passing squared distances (or distances when `NEED_SQRT` is also true) into
/// `passing_d` (capacity >= `FILL_CHUNK + 4`).
template <bool ZERO_SHIFT, bool NEED_D2, bool NEED_SQRT>
__attribute__((target("avx2"), always_inline))
inline size_t filter_chunk_avx2_inline(
    const PointInSegment& p,
    size_t chunk,
    size_t chunk_end,
    uint32_t* VESIN_RESTRICT passing_j,
    double* VESIN_RESTRICT passing_d
) {
    const double* VESIN_RESTRICT x = p.x;
    const double* VESIN_RESTRICT y = p.y;
    const double* VESIN_RESTRICT z = p.z;
    const __m256d vxi = _mm256_set1_pd(p.xi);
    const __m256d vyi = _mm256_set1_pd(p.yi);
    const __m256d vzi = _mm256_set1_pd(p.zi);
    const __m256d vsx = _mm256_set1_pd(p.shift_x);
    const __m256d vsy = _mm256_set1_pd(p.shift_y);
    const __m256d vsz = _mm256_set1_pd(p.shift_z);
    const __m256d vcut2 = _mm256_set1_pd(p.cutoff2);

    size_t n_passing = 0;
    size_t j = chunk;
    for (; j + 4 <= chunk_end; j += 4) {
        __m256d vx = _mm256_sub_pd(_mm256_loadu_pd(x + j), vxi);
        __m256d vy = _mm256_sub_pd(_mm256_loadu_pd(y + j), vyi);
        __m256d vz = _mm256_sub_pd(_mm256_loadu_pd(z + j), vzi);
        if constexpr (!ZERO_SHIFT) {
            vx = _mm256_add_pd(vx, vsx);
            vy = _mm256_add_pd(vy, vsy);
            vz = _mm256_add_pd(vz, vsz);
        }
        __m256d d2 = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)),
            _mm256_mul_pd(vz, vz)
        );
        auto mask = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_cmp_pd(d2, vcut2, _CMP_LT_OQ)));

        __m128i idx_vec = _mm_add_epi32(
            _mm_load_si128(reinterpret_cast<const __m128i*>(AVX2_IDX_LUT[mask])),
            _mm_set1_epi32(static_cast<int32_t>(j - chunk))
        );
        _mm_storeu_si128(reinterpret_cast<__m128i*>(passing_j + n_passing), idx_vec);

        if constexpr (NEED_D2) {
            __m256i perm = _mm256_load_si256(reinterpret_cast<const __m256i*>(AVX2_PERM_F64[mask]));
            __m256d cd2 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(d2), perm));
            _mm256_storeu_pd(passing_d + n_passing, cd2);
        }
        n_passing += static_cast<size_t>(AVX2_POPCNT4[mask]);
    }
    for (; j < chunk_end; j++) {
        auto vx = x[j] - p.xi;
        auto vy = y[j] - p.yi;
        auto vz = z[j] - p.zi;
        if constexpr (!ZERO_SHIFT) {
            vx += p.shift_x;
            vy += p.shift_y;
            vz += p.shift_z;
        }
        auto distance2 = vx * vx + vy * vy + vz * vz;
        passing_j[n_passing] = static_cast<uint32_t>(j - chunk);
        if constexpr (NEED_D2) {
            passing_d[n_passing] = distance2;
        }
        n_passing += (distance2 < p.cutoff2) ? 1 : 0;
    }

    if constexpr (NEED_SQRT) {
        size_t k = 0;
        for (; k + 4 <= n_passing; k += 4) {
            _mm256_storeu_pd(passing_d + k, _mm256_sqrt_pd(_mm256_loadu_pd(passing_d + k)));
        }
        for (; k < n_passing; k++) {
            passing_d[k] = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(passing_d[k])));
        }
    }
    return n_passing;
}

__attribute__((target("avx2"), noinline))
size_t count_in_range_avx2_entry(const PointInSegment& p, size_t begin, size_t end) {
    return count_in_range_avx2_inline(p, begin, end);
}

__attribute__((target("avx2"), noinline))
size_t filter_chunk_avx2_indices_entry(
    const PointInSegment& p,
    size_t chunk,
    size_t chunk_end,
    uint32_t* VESIN_RESTRICT passing_j
) {
    if (p.shift_x == 0.0 && p.shift_y == 0.0 && p.shift_z == 0.0) {
        return filter_chunk_avx2_inline<true, false, false>(p, chunk, chunk_end, passing_j, nullptr);
    }
    return filter_chunk_avx2_inline<false, false, false>(p, chunk, chunk_end, passing_j, nullptr);
}
#endif

/// Count the points in `[begin, end)` within the cutoff of the current point.
inline size_t count_in_range(const PointInSegment& p, size_t begin, size_t end) {
#if VESIN_HAS_RUNTIME_AVX2
    if ((end - begin) >= 16 && cpu_supports_avx2()) {
        return count_in_range_avx2_entry(p, begin, end);
    }
#endif
    const double* VESIN_RESTRICT x = p.x;
    const double* VESIN_RESTRICT y = p.y;
    const double* VESIN_RESTRICT z = p.z;

    size_t count = 0;
    for (size_t j = begin; j < end; j++) {
        auto vx = (x[j] - p.xi) + p.shift_x;
        auto vy = (y[j] - p.yi) + p.shift_y;
        auto vz = (z[j] - p.zi) + p.shift_z;
        auto distance2 = vx * vx + vy * vy + vz * vz;
        count += (distance2 < p.cutoff2) ? 1 : 0;
    }
    return count;
}

/// Call `callback(j, vector, distance2)` for all points `j` in `[begin, end)`
/// within the cutoff of the current point.
///
/// This first collects the passing candidates of a chunk in a small buffer,
/// without any branch, and only then calls the callback on them. Branching
/// directly on the distance check would mispredict a lot, since which
/// candidates pass is close to random.
template <typename Function>
inline void foreach_in_range(const PointInSegment& p, size_t begin, size_t end, Function&& callback) {
    const double* VESIN_RESTRICT x = p.x;
    const double* VESIN_RESTRICT y = p.y;
    const double* VESIN_RESTRICT z = p.z;

    // For very short ranges, the setup of the loops below costs more than the
    // branch mispredictions they avoid.
    constexpr size_t SHORT_RANGE = 8;
    if (end - begin <= SHORT_RANGE) {
        for (size_t j = begin; j < end; j++) {
            auto vector = Vector{
                (x[j] - p.xi) + p.shift_x,
                (y[j] - p.yi) + p.shift_y,
                (z[j] - p.zi) + p.shift_z,
            };
            auto distance2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
            if (distance2 < p.cutoff2) {
                callback(j, vector, distance2);
            }
        }
        return;
    }

#if VESIN_HAS_RUNTIME_AVX2
    if (cpu_supports_avx2()) {
        uint32_t passing_j[FILL_CHUNK + 4];
        for (size_t chunk = begin; chunk < end; chunk += FILL_CHUNK) {
            auto chunk_end = std::min(end, chunk + FILL_CHUNK);
            auto n_passing = filter_chunk_avx2_indices_entry(p, chunk, chunk_end, passing_j);
            for (size_t k = 0; k < n_passing; k++) {
                auto j = chunk + passing_j[k];
                auto vector = Vector{
                    (x[j] - p.xi) + p.shift_x,
                    (y[j] - p.yi) + p.shift_y,
                    (z[j] - p.zi) + p.shift_z,
                };
                auto distance2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                callback(j, vector, distance2);
            }
        }
        return;
    }
#endif

    uint32_t passing[FILL_CHUNK];
    for (size_t chunk = begin; chunk < end; chunk += FILL_CHUNK) {
        auto chunk_end = std::min(end, chunk + FILL_CHUNK);

        size_t n_passing = 0;
        for (size_t j = chunk; j < chunk_end; j++) {
            auto vx = (x[j] - p.xi) + p.shift_x;
            auto vy = (y[j] - p.yi) + p.shift_y;
            auto vz = (z[j] - p.zi) + p.shift_z;
            auto distance2 = vx * vx + vy * vy + vz * vz;
            passing[n_passing] = static_cast<uint32_t>(j - chunk);
            n_passing += (distance2 < p.cutoff2) ? 1 : 0;
        }

        for (size_t k = 0; k < n_passing; k++) {
            auto j = chunk + passing[k];
            auto vector = Vector{
                (x[j] - p.xi) + p.shift_x,
                (y[j] - p.yi) + p.shift_y,
                (z[j] - p.zi) + p.shift_z,
            };
            auto distance2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
            callback(j, vector, distance2);
        }
    }
}

/// Visit all the segments around the point at sorted position `sorted_i`,
/// calling `range_function(segment, begin, end)` for each range of candidates,
/// after setting the shift of `p` to the one of the segment. This takes care of
/// excluding the point itself (full list) or the points before it in the same
/// cell (half list).
template <typename Function>
inline void foreach_range(
    const std::vector<CellSegment>& segments,
    PointInSegment& p,
    size_t sorted_i,
    bool full,
    Function&& range_function
) {
    for (const auto& segment: segments) {
        p.shift_x = segment.shift[0];
        p.shift_y = segment.shift[1];
        p.shift_z = segment.shift[2];

        if (segment.contains_self) {
            if (full) {
                range_function(segment, segment.begin, sorted_i);
            }
            range_function(segment, sorted_i + 1, segment.end);
        } else {
            range_function(segment, segment.begin, segment.end);
        }
    }
}

} // namespace

/* ========================================================================== */
/*                       Parallel driver for the search                       */
/* ========================================================================== */

/// Below this number of points, `CellList::build()` runs on a single thread,
/// which is faster than dispatching the work to the thread pool.
static constexpr size_t MIN_PARALLEL_BUILD = 4096;

static double measure_candidate_cost_us();

double vesin::cpu::candidate_cost_us() {
    static const auto CANDIDATE_COST_US = measure_candidate_cost_us();
    return CANDIDATE_COST_US;
}

/// Number of points in each task given to the thread pool by the search
static size_t points_per_task(const CellList& cell_list, size_t n_points, size_t n_threads) {
    if (n_threads <= 1) {
        return std::max<size_t>(1, n_points);
    }

    // Aim for at least 8 tasks per thread for load balancing, but not tasks so
    // large that one of them could leave the others waiting.
    constexpr size_t TASKS_PER_THREAD = 8;
    constexpr size_t MAX_POINTS_PER_TASK = 256;
    auto points = n_points / (TASKS_PER_THREAD * n_threads);

    // Each task has to set up the segments of the cells it touches, make sure
    // this stays a small fraction of the work done in the task. If this would
    // leave some threads without work, we prefer to give them something to do
    // even if this means setting up the same segments multiple times.
    auto setup_cost = cell_list.segments_setup_cost();
    auto point_cost = cell_list.search_cost(n_points);
    auto min_points = static_cast<size_t>(std::ceil(4.0 * setup_cost / point_cost));
    min_points = std::min(min_points, n_points / n_threads);

    return std::clamp<size_t>(points, std::max<size_t>(1, min_points), MAX_POINTS_PER_TASK);
}

/// Call `function(sorted_i, segments)` for all the points in
/// `[begin, end)`, where `segments` are the segments for the cell containing
/// `sorted_i`, computed in `scratch`.
template <typename Function>
static void foreach_point(
    const CellList& cell_list,
    const CellListBuffersCPU& buffers,
    size_t begin,
    size_t end,
    std::vector<CellSegment>& scratch,
    Function&& function
) {
    const auto& cell_start = buffers.cell_start;
    // find the cell containing `begin`, skipping over empty cells
    auto it = std::upper_bound(cell_start.begin(), cell_start.end(), begin);
    auto cell = static_cast<size_t>(it - cell_start.begin()) - 1;

    auto sorted_i = begin;
    while (sorted_i < end) {
        auto cell_end = cell_start[cell + 1];
        if (cell_end > sorted_i) {
            cell_list.cell_segments(cell, scratch);

            auto last = std::min(cell_end, end);
            for (; sorted_i < last; sorted_i++) {
                function(sorted_i, scratch);
            }
        }
        cell += 1;
    }
}

#if VESIN_HAS_RUNTIME_AVX2
__attribute__((target("avx2")))
static void count_pairs_task_avx2(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    bool full,
    double cutoff2,
    size_t begin,
    size_t end,
    std::vector<CellSegment>& segments
) {
    auto p = PointInSegment{};
    p.x = buffers.sorted_x.data();
    p.y = buffers.sorted_y.data();
    p.z = buffers.sorted_z.data();
    p.cutoff2 = cutoff2;

    const auto& cell_start = buffers.cell_start;
    auto it = std::upper_bound(cell_start.begin(), cell_start.end(), begin);
    auto cell = static_cast<size_t>(it - cell_start.begin()) - 1;

    auto sorted_i = begin;
    while (sorted_i < end) {
        auto cell_end = cell_start[cell + 1];
        if (cell_end > sorted_i) {
            cell_list.cell_segments(cell, segments);

            auto last = std::min(cell_end, end);
            for (; sorted_i < last; sorted_i++) {
                p.xi = buffers.sorted_x[sorted_i];
                p.yi = buffers.sorted_y[sorted_i];
                p.zi = buffers.sorted_z[sorted_i];

                size_t count = 0;
                for (const auto& segment: segments) {
                    p.shift_x = segment.shift[0];
                    p.shift_y = segment.shift[1];
                    p.shift_z = segment.shift[2];

                    if (segment.contains_self) {
                        if (full) {
                            count += count_in_range_avx2_inline(p, segment.begin, sorted_i);
                        }
                        count += count_in_range_avx2_inline(p, sorted_i + 1, segment.end);
                    } else {
                        count += count_in_range_avx2_inline(p, segment.begin, segment.end);
                    }
                }

                buffers.pair_offsets[buffers.original_index[sorted_i] + 1] = count;
            }
        }
        cell += 1;
    }
}
#endif

/// Count the number of pairs for each point, storing it in
/// `buffers.pair_offsets[original_index + 1]`.
static void count_pairs(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    size_t n_points,
    size_t n_threads
) {
    auto& pool = ThreadPool::global();
    auto cutoff2 = options.cutoff * options.cutoff;

    auto task_size = points_per_task(cell_list, n_points, n_threads);
    auto n_tasks = (n_points + task_size - 1) / task_size;

    buffers.pair_offsets.resize(n_points + 1);
    buffers.pair_offsets[0] = 0;
    buffers.segments.resize(std::max<size_t>(1, n_threads));

#if VESIN_HAS_RUNTIME_AVX2
    const bool use_avx2 = cpu_supports_avx2();
#endif

    pool.run(n_threads, n_tasks, Scheduling::dynamic(1), [&](size_t task, size_t thread_id) {
        auto& segments = buffers.segments[thread_id];
        auto begin = task * task_size;
        auto end = std::min(n_points, begin + task_size);

#if VESIN_HAS_RUNTIME_AVX2
        if (use_avx2) {
            count_pairs_task_avx2(cell_list, buffers, options.full, cutoff2, begin, end, segments);
            return;
        }
#endif

        auto p = PointInSegment{};
        p.x = buffers.sorted_x.data();
        p.y = buffers.sorted_y.data();
        p.z = buffers.sorted_z.data();
        p.cutoff2 = cutoff2;

        foreach_point(cell_list, buffers, begin, end, segments, [&](size_t sorted_i, const std::vector<CellSegment>& cell_segments) {
            p.xi = buffers.sorted_x[sorted_i];
            p.yi = buffers.sorted_y[sorted_i];
            p.zi = buffers.sorted_z[sorted_i];

            size_t count = 0;
            foreach_range(cell_segments, p, sorted_i, options.full, [&](const CellSegment&, size_t range_begin, size_t range_end) {
                count += count_in_range(p, range_begin, range_end);
            });

            buffers.pair_offsets[buffers.original_index[sorted_i] + 1] = count;
        });
    });
}

#if VESIN_HAS_RUNTIME_AVX2
template <typename Writer>
__attribute__((target("avx2")))
static void fill_pairs_task_avx2(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    double cutoff2,
    size_t begin,
    size_t end,
    std::vector<CellSegment>& segments,
    const Writer& writer
) {
    auto p = PointInSegment{};
    p.x = buffers.sorted_x.data();
    p.y = buffers.sorted_y.data();
    p.z = buffers.sorted_z.data();
    p.cutoff2 = cutoff2;

    const auto* original_index = buffers.original_index.data();
    const auto* sorted_shifts = buffers.sorted_shifts.data();

    uint32_t passing_j[FILL_CHUNK + 4];
    double passing_d[FILL_CHUNK + 4];

    const auto& cell_start = buffers.cell_start;
    auto it = std::upper_bound(cell_start.begin(), cell_start.end(), begin);
    auto cell = static_cast<size_t>(it - cell_start.begin()) - 1;

    auto sorted_i = begin;
    while (sorted_i < end) {
        auto cell_end = cell_start[cell + 1];
        if (cell_end > sorted_i) {
            cell_list.cell_segments(cell, segments);

            auto last = std::min(cell_end, end);
            for (; sorted_i < last; sorted_i++) {
                p.xi = buffers.sorted_x[sorted_i];
                p.yi = buffers.sorted_y[sorted_i];
                p.zi = buffers.sorted_z[sorted_i];

                auto point_i = original_index[sorted_i];
                auto shift_i = sorted_shifts[sorted_i];
                auto offset = buffers.pair_offsets[point_i];

                for (const auto& segment: segments) {
                    p.shift_x = segment.shift[0];
                    p.shift_y = segment.shift[1];
                    p.shift_z = segment.shift[2];
                    auto shift = segment.cell_shift + shift_i;
                    const bool zero_shift = (p.shift_x == 0.0 && p.shift_y == 0.0 && p.shift_z == 0.0);

                    size_t range_begins[2];
                    size_t range_ends[2];
                    auto n_ranges = segment_subranges(segment, sorted_i, options.full, range_begins, range_ends);

                    for (size_t ri = 0; ri < n_ranges; ri++) {
                        for (size_t chunk = range_begins[ri]; chunk < range_ends[ri]; chunk += FILL_CHUNK) {
                            auto chunk_end = std::min(range_ends[ri], chunk + FILL_CHUNK);
                            auto n_passing = zero_shift
                                ? filter_chunk_avx2_inline<true, Writer::NEED_SQRT, Writer::NEED_SQRT>(
                                      p, chunk, chunk_end, passing_j, passing_d
                                  )
                                : filter_chunk_avx2_inline<false, Writer::NEED_SQRT, Writer::NEED_SQRT>(
                                      p, chunk, chunk_end, passing_j, passing_d
                                  );

                            for (size_t k = 0; k < n_passing; k++) {
                                auto sorted_j = chunk + passing_j[k];
                                auto vector = Vector{0.0, 0.0, 0.0};
                                if constexpr (Writer::NEED_VEC) {
                                    vector = Vector{
                                        (p.x[sorted_j] - p.xi) + p.shift_x,
                                        (p.y[sorted_j] - p.yi) + p.shift_y,
                                        (p.z[sorted_j] - p.zi) + p.shift_z,
                                    };
                                }
                                writer.write_presqrt(
                                    offset,
                                    point_i,
                                    original_index[sorted_j],
                                    shift - sorted_shifts[sorted_j],
                                    vector,
                                    passing_d[k]
                                );
                                offset += 1;
                            }
                        }
                    }
                }

                // Without padding, the pairs fill the whole range of this point
                // and this loop does nothing.
                auto pair_end = buffers.pair_offsets[point_i + 1];
                assert(options.padded_to > 0 || offset == pair_end);
                for (; offset < pair_end; offset++) {
                    writer.padding(offset, point_i);
                }
            }
        }
        cell += 1;
    }
}
#endif

/// Call `writer(offset, point_i, point_j, shift, vector, distance2)` for all
/// pairs, with `offset` starting at `buffers.pair_offsets[point_i]` for each
/// point. The remaining entries up to `buffers.pair_offsets[point_i + 1]` (only
/// used with `options.padded_to`) are filled with `writer.padding(offset,
/// point_i)`.
template <typename Writer>
static void fill_pairs(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    size_t n_points,
    size_t n_threads,
    const Writer& writer
) {
    auto& pool = ThreadPool::global();
    auto cutoff2 = options.cutoff * options.cutoff;

    auto task_size = points_per_task(cell_list, n_points, n_threads);
    auto n_tasks = (n_points + task_size - 1) / task_size;

    buffers.segments.resize(std::max<size_t>(1, n_threads));

#if VESIN_HAS_RUNTIME_AVX2
    const bool use_avx2 = cpu_supports_avx2();
#endif

    pool.run(n_threads, n_tasks, Scheduling::dynamic(1), [&](size_t task, size_t thread_id) {
        auto& segments = buffers.segments[thread_id];
        auto begin = task * task_size;
        auto end = std::min(n_points, begin + task_size);

#if VESIN_HAS_RUNTIME_AVX2
        if (use_avx2) {
            fill_pairs_task_avx2(cell_list, buffers, options, cutoff2, begin, end, segments, writer);
            return;
        }
#endif

        auto p = PointInSegment{};
        p.x = buffers.sorted_x.data();
        p.y = buffers.sorted_y.data();
        p.z = buffers.sorted_z.data();
        p.cutoff2 = cutoff2;

        const auto* original_index = buffers.original_index.data();
        const auto* sorted_shifts = buffers.sorted_shifts.data();

        foreach_point(cell_list, buffers, begin, end, segments, [&](size_t sorted_i, const std::vector<CellSegment>& cell_segments) {
            p.xi = buffers.sorted_x[sorted_i];
            p.yi = buffers.sorted_y[sorted_i];
            p.zi = buffers.sorted_z[sorted_i];

            auto point_i = original_index[sorted_i];
            auto shift_i = sorted_shifts[sorted_i];
            auto offset = buffers.pair_offsets[point_i];

            foreach_range(cell_segments, p, sorted_i, options.full, [&](const CellSegment& segment, size_t range_begin, size_t range_end) {
                auto shift = segment.cell_shift + shift_i;
                foreach_in_range(p, range_begin, range_end, [&](size_t sorted_j, const Vector& vector, double distance2) {
                    writer(offset, point_i, original_index[sorted_j], shift - sorted_shifts[sorted_j], vector, distance2);
                    offset += 1;
                });
            });

            // Without padding, the pairs fill the whole range of this point
            // and this loop does nothing.
            auto pair_end = buffers.pair_offsets[point_i + 1];
            assert(options.padded_to > 0 || offset == pair_end);
            for (; offset < pair_end; offset++) {
                writer.padding(offset, point_i);
            }
        });
    });
}

namespace {
/// Writer for `fill_pairs`, storing pairs in a `VesinNeighborList`.
template <bool RETURN_SHIFTS, bool RETURN_DISTANCES, bool RETURN_VECTORS>
struct NeighborListWriter {
    static constexpr bool NEED_SQRT = RETURN_DISTANCES;
    static constexpr bool NEED_VEC = RETURN_VECTORS;
    size_t (*pairs)[2];
    int32_t (*shifts)[3];
    double* distances;
    double (*vectors)[3];

    void operator()(size_t offset, size_t point_i, size_t point_j, const CellShift& shift, const Vector& vector, double distance2) const {
        write_presqrt(offset, point_i, point_j, shift, vector, RETURN_DISTANCES ? std::sqrt(distance2) : distance2);
    }

    inline void write_presqrt(size_t offset, size_t point_i, size_t point_j, const CellShift& shift, const Vector& vector, double distance) const {
        pairs[offset][0] = point_i;
        pairs[offset][1] = point_j;

        if (RETURN_SHIFTS) {
            shifts[offset][0] = shift[0];
            shifts[offset][1] = shift[1];
            shifts[offset][2] = shift[2];
        }

        if (RETURN_DISTANCES) {
            distances[offset] = distance;
        }

        if (RETURN_VECTORS) {
            vectors[offset][0] = vector[0];
            vectors[offset][1] = vector[1];
            vectors[offset][2] = vector[2];
        }
    }

    void padding(size_t offset, size_t point_i) const {
        pairs[offset][0] = point_i;
        pairs[offset][1] = std::numeric_limits<size_t>::max();

        if (RETURN_SHIFTS) {
            shifts[offset][0] = 0;
            shifts[offset][1] = 0;
            shifts[offset][2] = 0;
        }

        if (RETURN_DISTANCES) {
            distances[offset] = 0.0;
        }

        if (RETURN_VECTORS) {
            vectors[offset][0] = 0.0;
            vectors[offset][1] = 0.0;
            vectors[offset][2] = 0.0;
        }
    }
};

/// Writer for `fill_pairs`, storing pairs in `VerletCandidates`
struct CandidatesWriter {
    static constexpr bool NEED_SQRT = false;
    static constexpr bool NEED_VEC = false;
    uint32_t* second;
    uint32_t* shifts;

    inline void write_presqrt(size_t offset, size_t point_i, size_t point_j, const CellShift& shift, const Vector& vector, double distance) const {
        (*this)(offset, point_i, point_j, shift, vector, distance);
    }

    void operator()(size_t offset, size_t point_i, size_t point_j, const CellShift& shift, const Vector& vector, double distance2) const {
        (void)point_i;
        (void)vector;
        (void)distance2;

        // `cell_list_candidates()` checks that all shifts can be packed
        // before searching for pairs
        assert(VerletCandidates::can_pack(shift));
        second[offset] = static_cast<uint32_t>(point_j);
        shifts[offset] = VerletCandidates::pack_shift(shift);
    }

    void padding(size_t offset, size_t point_i) const {
        (void)this;
        (void)offset;
        (void)point_i;

        // the candidates are never padded
        assert(false && "this should not be reachable");
    }
};
} // namespace

namespace {
/// Result of `build_cell_list()`, completed by `compute_pair_offsets()`
struct CountedPairs {
    /// Total number of pairs, set by `compute_pair_offsets()`
    size_t n_pairs;
    /// Maximal number of threads to use
    size_t max_threads;
    /// Number of threads to use to build the cell list and count the pairs
    size_t search_threads;
    /// Estimated cost of searching around all points once, in microseconds
    double search_cost;
};
} // namespace

/// Build the cell list for the given points, and pick the number of threads
/// to use for the search.
static CountedPairs build_cell_list(
    CellList& cell_list,
    const Vector* points,
    size_t n_points,
    VesinOptions options
) {
    auto counted = CountedPairs();
    counted.n_pairs = 0;

    // Determine the number of threads to use based on the estimated cost of
    // the search, and the cost of dispatching work to the thread pool. For
    // small systems, running on a single thread is faster.
    counted.max_threads = std::max<size_t>(1, static_cast<size_t>(options.n_threads));
    counted.max_threads = std::min(counted.max_threads, std::max<size_t>(1, n_points));

    counted.search_cost = static_cast<double>(n_points) * cell_list.search_cost(n_points) * candidate_cost_us();

    auto n_run_calls = size_t(1);
    if (n_points >= MIN_PARALLEL_BUILD) {
        // building the cell list can be split in a few calls to the thread
        // pool for large systems
        n_run_calls += 3;
    }
    counted.search_threads = pick_n_threads(counted.search_cost, n_run_calls, counted.max_threads);

    cell_list.build(points, n_points, counted.search_threads);

    return counted;
}

/// Count the number of pairs for each point after `build_cell_list()`, setting
/// `buffers.pair_offsets` to the offsets at which each point should start
/// writing its pairs, and `counted.n_pairs` to the total number of pairs.
static void compute_pair_offsets(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    size_t n_points,
    CountedPairs& counted
) {
    auto thread_count = counted.search_threads;

    // First count all neighbours per point, then get the write offset for each
    // point in the output array.
    count_pairs(cell_list, buffers, options, n_points, thread_count);
    if (options.padded_to > 0) {
        assert(options.full);

        // Each point gets exactly `padded_to` slots in the output array, the
        // ones not used by actual neighbors are filled with padding when
        // writing the pairs.
        auto max_neighbors = *std::max_element(buffers.pair_offsets.begin(), buffers.pair_offsets.end());
        if (max_neighbors > options.padded_to) {
            auto first = std::find_if(buffers.pair_offsets.begin(), buffers.pair_offsets.end(), [&](size_t count) {
                return count > options.padded_to;
            });
            // `pair_offsets[i + 1]` is the number of neighbors of point `i`
            auto point = static_cast<size_t>(first - buffers.pair_offsets.begin()) - 1;
            throw_too_many_neighbors(point, max_neighbors, n_points, options);
        }

        for (size_t i = 0; i <= n_points; i++) {
            buffers.pair_offsets[i] = i * options.padded_to;
        }
    } else {
        inclusive_prefix_sum(buffers.pair_offsets, buffers.partial_sums, thread_count);
    }
    counted.n_pairs = buffers.pair_offsets[n_points];
}

/// Write all the pairs with `writer`, after `compute_pair_offsets()`
template <typename Writer>
static void write_pairs(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    const CountedPairs& counted,
    size_t n_points,
    const Writer& writer
) {
    // Now that we know how many pairs there are, check again how many threads
    // to use to write them out.
    auto fill_cost = counted.search_cost + static_cast<double>(counted.n_pairs) * PAIR_COST * candidate_cost_us();
    auto thread_count = pick_n_threads(fill_cost, 1, counted.max_threads);

    fill_pairs(cell_list, buffers, options, n_points, thread_count, writer);
}

template <bool RETURN_SHIFTS, bool RETURN_DISTANCES, bool RETURN_VECTORS>
static void write_neighbors(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    const CountedPairs& counted,
    size_t n_points,
    VesinNeighborList& neighbors
) {
    auto writer = NeighborListWriter<RETURN_SHIFTS, RETURN_DISTANCES, RETURN_VECTORS>{
        neighbors.pairs,
        neighbors.shifts,
        neighbors.distances,
        neighbors.vectors,
    };
    write_pairs(cell_list, buffers, options, counted, n_points, writer);
}

template <bool RETURN_SHIFTS, bool RETURN_DISTANCES, bool RETURN_VECTORS>
static void write_neighbors_single_pass_scalar(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    size_t n_points,
    GrowableNeighborList& neighbors
) {
    buffers.pair_offsets.resize(n_points);
    const auto* original_index = buffers.original_index.data();
    auto* sorted_of_point = buffers.pair_offsets.data();
    for (size_t s = 0; s < n_points; s++) {
        sorted_of_point[original_index[s]] = s;
    }

    constexpr size_t CACHE_SIZE = 16;
    constexpr size_t CACHE_MASK = CACHE_SIZE - 1;
    if (buffers.segments.size() < CACHE_SIZE) {
        buffers.segments.resize(CACHE_SIZE);
    }
    auto cache_cell = std::array<size_t, CACHE_SIZE>{};
    cache_cell.fill(std::numeric_limits<size_t>::max());

    auto p = PointInSegment{};
    p.x = buffers.sorted_x.data();
    p.y = buffers.sorted_y.data();
    p.z = buffers.sorted_z.data();
    p.cutoff2 = options.cutoff * options.cutoff;

    const auto* point_cell = buffers.point_cell.data();
    const auto* sorted_shifts = buffers.sorted_shifts.data();

    size_t offset = 0;
    auto writer = NeighborListWriter<RETURN_SHIFTS, RETURN_DISTANCES, RETURN_VECTORS>{
        neighbors.neighbors.pairs,
        neighbors.neighbors.shifts,
        neighbors.neighbors.distances,
        neighbors.neighbors.vectors,
    };

    for (size_t point_i = 0; point_i < n_points; point_i++) {
        auto cell = static_cast<size_t>(point_cell[point_i]);
        auto slot = cell & CACHE_MASK;
        if (cache_cell[slot] != cell) {
            cell_list.cell_segments(cell, buffers.segments[slot]);
            cache_cell[slot] = cell;
        }
        const auto& segments = buffers.segments[slot];

        auto sorted_i = sorted_of_point[point_i];
        p.xi = buffers.sorted_x[sorted_i];
        p.yi = buffers.sorted_y[sorted_i];
        p.zi = buffers.sorted_z[sorted_i];
        auto shift_i = sorted_shifts[sorted_i];

        foreach_range(segments, p, sorted_i, options.full, [&](const CellSegment& segment, size_t range_begin, size_t range_end) {
            auto shift = segment.cell_shift + shift_i;
            foreach_in_range(p, range_begin, range_end, [&](size_t sorted_j, const Vector& vector, double distance2) {
                if (offset == neighbors.capacity) {
                    auto new_cap = std::max(offset + 1, neighbors.capacity + neighbors.capacity / 2);
                    neighbors.neighbors.length = offset;
                    neighbors.grow(new_cap);
                    writer.pairs = neighbors.neighbors.pairs;
                    writer.shifts = neighbors.neighbors.shifts;
                    writer.distances = neighbors.neighbors.distances;
                    writer.vectors = neighbors.neighbors.vectors;
                }
                writer(offset, point_i, original_index[sorted_j], shift - sorted_shifts[sorted_j], vector, distance2);
                offset += 1;
            });
        });
    }

    neighbors.neighbors.length = offset;
}

#if VESIN_HAS_RUNTIME_AVX2
template <bool RETURN_SHIFTS, bool RETURN_DISTANCES, bool RETURN_VECTORS>
__attribute__((target("avx2")))
static void write_neighbors_single_pass_avx2(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    size_t n_points,
    GrowableNeighborList& neighbors
) {
    buffers.pair_offsets.resize(n_points);
    const auto* original_index = buffers.original_index.data();
    auto* sorted_of_point = buffers.pair_offsets.data();
    for (size_t s = 0; s < n_points; s++) {
        sorted_of_point[original_index[s]] = s;
    }

    constexpr size_t CACHE_SIZE = 16;
    constexpr size_t CACHE_MASK = CACHE_SIZE - 1;
    if (buffers.segments.size() < CACHE_SIZE) {
        buffers.segments.resize(CACHE_SIZE);
    }
    auto cache_cell = std::array<size_t, CACHE_SIZE>{};
    cache_cell.fill(std::numeric_limits<size_t>::max());

    auto p = PointInSegment{};
    p.x = buffers.sorted_x.data();
    p.y = buffers.sorted_y.data();
    p.z = buffers.sorted_z.data();
    p.cutoff2 = options.cutoff * options.cutoff;

    const auto* point_cell = buffers.point_cell.data();
    const auto* sorted_shifts = buffers.sorted_shifts.data();

    uint32_t passing_j[FILL_CHUNK + 4];
    double passing_d[FILL_CHUNK + 4];

    size_t offset = 0;
    auto writer = NeighborListWriter<RETURN_SHIFTS, RETURN_DISTANCES, RETURN_VECTORS>{
        neighbors.neighbors.pairs,
        neighbors.neighbors.shifts,
        neighbors.neighbors.distances,
        neighbors.neighbors.vectors,
    };

    for (size_t point_i = 0; point_i < n_points; point_i++) {
        auto cell = static_cast<size_t>(point_cell[point_i]);
        auto slot = cell & CACHE_MASK;
        if (cache_cell[slot] != cell) {
            cell_list.cell_segments(cell, buffers.segments[slot]);
            cache_cell[slot] = cell;
        }
        const auto& segments = buffers.segments[slot];

        auto sorted_i = sorted_of_point[point_i];
        p.xi = buffers.sorted_x[sorted_i];
        p.yi = buffers.sorted_y[sorted_i];
        p.zi = buffers.sorted_z[sorted_i];
        auto shift_i = sorted_shifts[sorted_i];

        for (const auto& segment: segments) {
            p.shift_x = segment.shift[0];
            p.shift_y = segment.shift[1];
            p.shift_z = segment.shift[2];
            auto shift = segment.cell_shift + shift_i;
            const bool zero_shift = (p.shift_x == 0.0 && p.shift_y == 0.0 && p.shift_z == 0.0);

            size_t range_begins[2];
            size_t range_ends[2];
            auto n_ranges = segment_subranges(segment, sorted_i, options.full, range_begins, range_ends);

            for (size_t ri = 0; ri < n_ranges; ri++) {
                auto range_begin = range_begins[ri];
                auto range_end = range_ends[ri];
                for (size_t chunk = range_begin; chunk < range_end; chunk += FILL_CHUNK) {
                    auto chunk_end = std::min(range_end, chunk + FILL_CHUNK);
                    auto n_passing = zero_shift
                        ? filter_chunk_avx2_inline<true, RETURN_DISTANCES, RETURN_DISTANCES>(
                              p, chunk, chunk_end, passing_j, passing_d
                          )
                        : filter_chunk_avx2_inline<false, RETURN_DISTANCES, RETURN_DISTANCES>(
                              p, chunk, chunk_end, passing_j, passing_d
                          );

                    if (offset + n_passing > neighbors.capacity) {
                        auto needed = offset + n_passing;
                        auto new_cap = std::max(needed, neighbors.capacity + neighbors.capacity / 2);
                        neighbors.neighbors.length = offset;
                        neighbors.grow(new_cap);
                        writer.pairs = neighbors.neighbors.pairs;
                        writer.shifts = neighbors.neighbors.shifts;
                        writer.distances = neighbors.neighbors.distances;
                        writer.vectors = neighbors.neighbors.vectors;
                    }

                    for (size_t k = 0; k < n_passing; k++) {
                        auto sorted_j = chunk + passing_j[k];
                        auto vector = Vector{0.0, 0.0, 0.0};
                        if constexpr (RETURN_VECTORS) {
                            vector = Vector{
                                (p.x[sorted_j] - p.xi) + p.shift_x,
                                (p.y[sorted_j] - p.yi) + p.shift_y,
                                (p.z[sorted_j] - p.zi) + p.shift_z,
                            };
                        }
                        writer.write_presqrt(
                            offset,
                            point_i,
                            original_index[sorted_j],
                            shift - sorted_shifts[sorted_j],
                            vector,
                            passing_d[k]
                        );
                        offset += 1;
                    }
                }
            }
        }
    }

    neighbors.neighbors.length = offset;
}
#endif

template <bool RETURN_SHIFTS, bool RETURN_DISTANCES, bool RETURN_VECTORS>
static void write_neighbors_single_pass(
    const CellList& cell_list,
    CellListBuffersCPU& buffers,
    VesinOptions options,
    size_t n_points,
    GrowableNeighborList& neighbors
) {
#if VESIN_HAS_RUNTIME_AVX2
    if (cpu_supports_avx2()) {
        write_neighbors_single_pass_avx2<RETURN_SHIFTS, RETURN_DISTANCES, RETURN_VECTORS>(
            cell_list, buffers, options, n_points, neighbors
        );
        return;
    }
#endif
    write_neighbors_single_pass_scalar<RETURN_SHIFTS, RETURN_DISTANCES, RETURN_VECTORS>(
        cell_list, buffers, options, n_points, neighbors
    );
}

void vesin::cpu::cell_list_neighbors(
    const Vector* points,
    size_t n_points,
    BoundingBox box,
    VesinOptions options,
    CellListBuffersCPU& buffers,
    VesinNeighborList& raw_neighbors,
    size_t& capacity
) {
    assert(options.algorithm == VesinCellList);

    auto cell_list = CellList(buffers, std::move(box), options.cutoff, n_points, options.full);
    auto counted = build_cell_list(cell_list, points, n_points, options);

    auto flags = (options.return_shifts ? 0b100 : 0)
               | (options.return_distances ? 0b010 : 0)
               | (options.return_vectors ? 0b001 : 0);

    // On single-threaded warm calls without padding or caller-managed output
    // arrays, iterate directly in `point_i` order to eliminate the separate
    // `count_pairs` pass while preserving identical sorted-by-`i` output and
    // exact cold-call peak memory.
    if (counted.search_threads == 1 && !options.pre_allocated_outputs && options.padded_to == 0 && capacity > 0) {
        auto neighbors = GrowableNeighborList{raw_neighbors, capacity, options};
        neighbors.reset();

        auto write_sp = &write_neighbors_single_pass<false, false, false>;
        switch (flags) {
            case 0b000: write_sp = &write_neighbors_single_pass<false, false, false>; break;
            case 0b001: write_sp = &write_neighbors_single_pass<false, false, true>; break;
            case 0b010: write_sp = &write_neighbors_single_pass<false, true, false>; break;
            case 0b011: write_sp = &write_neighbors_single_pass<false, true, true>; break;
            case 0b100: write_sp = &write_neighbors_single_pass<true, false, false>; break;
            case 0b101: write_sp = &write_neighbors_single_pass<true, false, true>; break;
            case 0b110: write_sp = &write_neighbors_single_pass<true, true, false>; break;
            case 0b111: write_sp = &write_neighbors_single_pass<true, true, true>; break;
            default: assert(false && "this should not be reachable");
        }

        write_sp(cell_list, buffers, options, n_points, neighbors);
        capacity = neighbors.capacity;
        return;
    }

    compute_pair_offsets(cell_list, buffers, options, n_points, counted);

    // Allocate output buffers at least as large as the retained capacity,
    // growing to `n_pairs` when needed.
    auto neighbors = GrowableNeighborList{raw_neighbors, capacity, options};
    neighbors.reset();
    neighbors.grow(counted.n_pairs);

    // Pick the correct instanciation of write_neighbors
    auto write = &write_neighbors<false, false, false>;
    switch (flags) {
        // the three boolean flags are (shifts, distances, vectors)
        case 0b000: write = &write_neighbors<false, false, false>; break;
        case 0b001: write = &write_neighbors<false, false, true>; break;
        case 0b010: write = &write_neighbors<false, true, false>; break;
        case 0b011: write = &write_neighbors<false, true, true>; break;
        case 0b100: write = &write_neighbors<true, false, false>; break;
        case 0b101: write = &write_neighbors<true, false, true>; break;
        case 0b110: write = &write_neighbors<true, true, false>; break;
        case 0b111: write = &write_neighbors<true, true, true>; break;
        default: assert(false && "this should not be reachable");
    }

    // Actually fill the output buffers with the neighbour pairs. Each point
    // writes to a separate range of the output array, so no locks are needed.
    write(cell_list, buffers, options, counted, n_points, raw_neighbors);

    neighbors.neighbors.length = counted.n_pairs;
    capacity = neighbors.capacity;
}

bool vesin::cpu::cell_list_candidates(
    const Vector* points,
    size_t n_points,
    BoundingBox box,
    VesinOptions options,
    CellListBuffersCPU& buffers,
    VerletCandidates& candidates
) {
    if (n_points > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    auto cell_list = CellList(buffers, std::move(box), options.cutoff, n_points, options.full);
    auto counted = build_cell_list(cell_list, points, n_points, options);

    // Check that all the shifts can be packed before searching for pairs. The
    // shift of a pair is `segment.cell_shift + shift_i - shift_j` (see
    // `fill_pairs()`), where the first term is bounded by
    // `max_segment_shift()`, and the two others are the shifts wrapping the
    // points back into the box.
    if (n_points > 0) {
        auto min_wrap = buffers.sorted_shifts[0];
        auto max_wrap = buffers.sorted_shifts[0];
        for (const auto& shift: buffers.sorted_shifts) {
            for (size_t d = 0; d < 3; d++) {
                min_wrap[d] = std::min(min_wrap[d], shift[d]);
                max_wrap[d] = std::max(max_wrap[d], shift[d]);
            }
        }

        auto max_segment_shift = cell_list.max_segment_shift();
        for (size_t d = 0; d < 3; d++) {
            // computed in 64-bit to avoid any overflow
            auto max_shift = static_cast<int64_t>(max_segment_shift[d])
                           + static_cast<int64_t>(max_wrap[d])
                           - static_cast<int64_t>(min_wrap[d]);
            if (max_shift > VerletCandidates::MAX_SHIFT) {
                return false;
            }
        }
    }

    compute_pair_offsets(cell_list, buffers, options, n_points, counted);

    candidates.offsets = buffers.pair_offsets;
    candidates.second.resize(counted.n_pairs);
    candidates.shifts.resize(counted.n_pairs);

    auto writer = CandidatesWriter{
        candidates.second.data(),
        candidates.shifts.data(),
    };
    write_pairs(cell_list, buffers, options, counted, n_points, writer);

    return true;
}

static double measure_candidate_cost_us() {
    // This is used to decide how many threads to use, so we want it to be as
    // reproducible as possible, taking the minimal time over a few iterations.
    constexpr int32_t N_ITERS = 20;
    constexpr double CUTOFF = 3.0;
    constexpr size_t REPLICAS = 3;

    // a 3x3x3 supercell of diamond
    double A = 3.567;
    auto unit_cell = std::vector<Vector>{
        {0.0,      0.0,      0.0},
        {0.25*A,   0.25*A,   0.25*A},
        {0.0,      0.5*A,    0.5*A},
        {0.25*A,   0.75*A,   0.75*A},
        {0.5*A,    0.0,      0.5*A},
        {0.75*A,   0.25*A,   0.75*A},
        {0.5*A,    0.5*A,    0.0},
        {0.75*A,   0.75*A,   0.25*A},
    };

    auto points = std::vector<Vector>();
    points.reserve(unit_cell.size() * REPLICAS * REPLICAS * REPLICAS);
    for (size_t x = 0; x < REPLICAS; x++) {
        for (size_t y = 0; y < REPLICAS; y++) {
            for (size_t z = 0; z < REPLICAS; z++) {
                for (const auto& point: unit_cell) {
                    points.push_back(Vector{
                        point[0] + A * static_cast<double>(x),
                        point[1] + A * static_cast<double>(y),
                        point[2] + A * static_cast<double>(z),
                    });
                }
            }
        }
    }
    auto box_length = A * static_cast<double>(REPLICAS);

    std::array<std::array<double, 3>, 3> matrix = {{
        {{box_length, 0.0, 0.0}},
        {{0.0, box_length, 0.0}},
        {{0.0, 0.0, box_length}},
    }};
    bool periodic[3] = {true, true, true};

    auto options = VesinOptions{};
    options.cutoff = CUTOFF;
    options.full = true;

    auto buffers = CellListBuffersCPU();
    auto cell_list = CellList(buffers, BoundingBox(matrix, periodic), CUTOFF, points.size(), options.full);
    cell_list.build(points.data(), points.size(), 1);

    double elapsed = std::numeric_limits<double>::max();
    for (int32_t rep = 0; rep < N_ITERS; rep++) {
        auto start = std::chrono::high_resolution_clock::now();
        count_pairs(cell_list, buffers, options, points.size(), 1);
        auto end = std::chrono::high_resolution_clock::now();
        elapsed = std::min(elapsed, std::chrono::duration<double, std::micro>(end - start).count());
    }

    return elapsed / (static_cast<double>(points.size()) * cell_list.search_cost(points.size()));
}

/* ========================================================================== */
/*                          Cell list construction                            */
/* ========================================================================== */

/// Hard upper bound on the number of cells (2^21), to keep memory consumption
/// under control when the bounding box is much larger than the cutoff.
static constexpr double MAX_NUMBER_OF_CELLS = 1 << 21;

/// Also limit the number of cells to `2 x n_points`. This only matters when the
/// bounding box is mostly empty to prevent creating too many cells.
static constexpr double MAX_CELLS_PER_POINT = 2.0;

/// Limit the number of cells per cutoff we try, which also limits the size of
/// the search stencil.
static constexpr int32_t MAX_CELLS_PER_CUTOFF = 6;

/// Cost of visiting one segment of points around one point, in units of the
/// cost of checking one candidate pair.
static constexpr double SEGMENT_VISIT_COST = 6.0;

/// Cost of setting up one segment of the stencil for one (non-empty) cell, in
/// units of the cost of checking one candidate pair.
static constexpr double SEGMENT_SETUP_COST = 15.0;

/// Shrink `n_cells` until the three dimensions multiply to `max_cells` or less.
static void fit_cells_in_budget(Vector& n_cells, double max_cells) {
    auto total = n_cells[0] * n_cells[1] * n_cells[2];
    if (total <= max_cells) {
        return;
    }

    // Scale all three at once to get close in one step, keeping roughly the
    // ratio of cells in each direction,
    auto ratio = std::cbrt(max_cells / total);
    for (size_t d = 0; d < 3; d++) {
        n_cells[d] = std::max(1.0, std::trunc(n_cells[d] * ratio));
    }

    // then walk the largest dimension down, since rounding each dimension
    // separately can leave the product just above the budget.
    total = n_cells[0] * n_cells[1] * n_cells[2];
    while (total > max_cells) {
        size_t largest = 0;
        for (size_t d = 1; d < 3; d++) {
            if (n_cells[d] > n_cells[largest]) {
                largest = d;
            }
        }

        if (n_cells[largest] <= 1.0) {
            break;
        }

        n_cells[largest] -= 1.0;
        total = n_cells[0] * n_cells[1] * n_cells[2];
    }
}

/// Function to compute both quotient and remainder of the division of a by b.
/// This function follows Python convention, making sure the remainder have the
/// same sign as `b`.
static inline std::tuple<int32_t, int32_t> divmod(int32_t a, size_t b) {
    assert(b < (std::numeric_limits<int32_t>::max()));
    auto b_32 = static_cast<int32_t>(b);
    if (a >= 0) {
        if (a < b_32) {
            return std::make_tuple(int32_t(0), a);
        }
        auto shifted = a - b_32;
        if (shifted < b_32) {
            return std::make_tuple(int32_t(1), shifted);
        }
    } else if (a >= -b_32) {
        return std::make_tuple(int32_t(-1), a + b_32);
    }
    auto quotient = a / b_32;
    auto remainder = a % b_32;
    if (remainder < 0) {
        remainder += b_32;
        quotient -= 1;
    }
    return std::make_tuple(quotient, remainder);
}

/// Apply the `divmod` function to three components at the time
static std::tuple<std::array<int32_t, 3>, std::array<int32_t, 3>>
divmod(std::array<int32_t, 3> a, std::array<size_t, 3> b) {
    auto [qx, rx] = divmod(a[0], b[0]);
    auto [qy, ry] = divmod(a[1], b[1]);
    auto [qz, rz] = divmod(a[2], b[2]);
    return std::make_tuple(
        std::array<int32_t, 3>{qx, qy, qz},
        std::array<int32_t, 3>{rx, ry, rz}
    );
}

/// True when no point of the cell at `(dx, dy, dz)` cells from the current
/// one can be within the cutoff of any point of the current cell, so the
/// whole cell can be skipped without looking at its contents.
///
/// Two points in cells `delta` apart are separated by `(delta + w) . cell`
/// for some `w` in `[-1, 1]^3`. Projecting on `v = delta . cell` bounds
/// their distance below by `|v| - sum_d |cell_d . v| / |v|`, which is
/// rearranged here into `gap = |v|^2 - sum_d |cell_d . v|` to avoid a
/// square root and a division.
static bool offset_out_of_reach(
    const std::array<Vector, 3>& cell_vectors,
    int32_t dx,
    int32_t dy,
    int32_t dz,
    double cutoff2
) {
    auto v = cell_vectors[0] * static_cast<double>(dx)
           + cell_vectors[1] * static_cast<double>(dy)
           + cell_vectors[2] * static_cast<double>(dz);

    auto v2 = v.dot(v);
    auto reach = std::abs(cell_vectors[0].dot(v))
               + std::abs(cell_vectors[1].dot(v))
               + std::abs(cell_vectors[2].dot(v));

    auto gap = v2 - reach;
    return gap > 0.0 && gap * gap >= cutoff2 * v2;
}

/// Number of periodic directions in `box`
static size_t count_periodic(const BoundingBox& box) {
    size_t n_periodic = 0;
    for (size_t d = 0; d < 3; d++) {
        if (box.periodic(d)) {
            n_periodic += 1;
        }
    }
    return n_periodic;
}

/// Number of cells in each direction of the grid with `cells_per_cutoff` cells
/// across one cutoff, with at most `max_cells` cells in total.
static Vector grid_n_cells(
    const BoundingBox& box,
    double cutoff,
    double max_cells,
    int32_t cells_per_cutoff
) {
    auto distances_between_faces = box.distances_between_faces();
    auto n_periodic = count_periodic(box);

    auto n_cells = Vector{0.0, 0.0, 0.0};
    for (size_t d = 0; d < 3; d++) {
        // Refining a non-periodic direction under mixed periodicity buys
        // nothing: `n_search` there is widened below to cover the whole extent
        // regardless, so a finer grid sweeps the same points in more cells.
        auto dim_cells_per_cutoff = cells_per_cutoff;
        if (n_periodic > 0 && n_periodic < 3 && !box.periodic(d)) {
            dim_cells_per_cutoff = 1;
        }

        n_cells[d] = std::clamp(
            std::trunc(dim_cells_per_cutoff * distances_between_faces[d] / cutoff),
            1.0,
            max_cells
        );
    }

    assert(std::isfinite(n_cells[0]) && std::isfinite(n_cells[1]) && std::isfinite(n_cells[2]));

    fit_cells_in_budget(n_cells, max_cells);

    return n_cells;
}

/// Build the cell grid with `n_cells` cells in each direction (as given by
/// `grid_n_cells()`), and the corresponding search stencil.
static CellGrid make_grid(
    const BoundingBox& box,
    double cutoff,
    const Vector& n_cells,
    bool full
) {
    auto distances_between_faces = box.distances_between_faces();
    auto n_periodic = count_periodic(box);

    auto grid = CellGrid();
    auto n_search = std::array<int32_t, 3>{0, 0, 0};
    for (size_t d = 0; d < 3; d++) {
        grid.n_cells[d] = static_cast<size_t>(n_cells[d]);

        // number of cells to search in each direction to make sure all
        // possible pairs below the cutoff are accounted for.
        n_search[d] = static_cast<int32_t>(std::ceil(cutoff * n_cells[d] / distances_between_faces[d]));
        if (n_search[d] < 1) {
            n_search[d] = 1;
        }

        if (!box.periodic(d)) {
            // A non-periodic direction never searches past its own extent, so
            // we can reduce the search size.
            auto extent = static_cast<int32_t>(grid.n_cells[d]) - 1;
            n_search[d] = n_periodic > 0 ? extent : std::min(n_search[d], extent);
        }
    }

    // Cells are only all the same parallelepiped when every direction wraps the
    // same way; under mixed periodicity the non-periodic directions are
    // searched to their full extent instead.
    auto can_prune_offsets = (n_periodic == 3 || n_periodic == 0);
    auto cell_vectors = std::array<Vector, 3>();
    if (n_periodic == 3) {
        const auto& matrix = box.matrix();
        for (size_t d = 0; d < 3; d++) {
            cell_vectors[d] = Vector{matrix[d]} * (1.0 / n_cells[d]);
        }
    } else if (n_periodic == 0) {
        for (size_t d = 0; d < 3; d++) {
            cell_vectors[d] = Vector{0.0, 0.0, 0.0};
            cell_vectors[d][d] = distances_between_faces[d] / n_cells[d];
        }
    }

    // Build the rows of the full stencil. Pruning is based on the length of
    // the offset vector, so the stencil is symmetric: if `(dx, dy, dz)` is in,
    // so is `(-dx, -dy, -dz)`. Each row covers the smallest range of `dx`
    // containing all the offsets in reach, which keeps the visited points
    // contiguous in memory.
    auto cutoff2 = cutoff * cutoff;
    for (int32_t dz = -n_search[2]; dz <= n_search[2]; dz++) {
        for (int32_t dy = -n_search[1]; dy <= n_search[1]; dy++) {
            int32_t dx_min = -n_search[0];
            int32_t dx_max = n_search[0];
            if (can_prune_offsets) {
                // Only the first and last offsets in reach matter, so we scan
                // inwards from both ends of the row.
                while (dx_min <= dx_max && offset_out_of_reach(cell_vectors, dx_min, dy, dz, cutoff2)) {
                    dx_min += 1;
                }

                if (dx_min > dx_max) {
                    // no offset in reach in this row
                    continue;
                }

                while (dx_max > dx_min && offset_out_of_reach(cell_vectors, dx_max, dy, dz, cutoff2)) {
                    dx_max -= 1;
                }
            }

            if (full) {
                grid.rows.push_back({dy, dz, dx_min, dx_max});
            } else {
                // For a half list, keep only a canonical half of the stencil:
                // for every nonzero offset keep exactly one of `{v, -v}`, the
                // one whose last nonzero component is positive in (x, y, z)
                // order. All the rows with `dz > 0`, or `dz == 0 && dy > 0`
                // are fully in, and for `dy == dz == 0` only `dx > 0` is. The
                // cell itself is visited, starting after the current point.
                if (dz > 0 || (dz == 0 && dy > 0)) {
                    grid.rows.push_back({dy, dz, dx_min, dx_max});
                } else if (dz == 0 && dy == 0) {
                    assert(dx_min <= 0 && dx_max >= 0);
                    grid.rows.push_back({dy, dz, 0, dx_max});
                }
            }
        }
    }

    return grid;
}

namespace {
/// Size of the search stencil, as used by the cost model
struct StencilSize {
    /// Total number of cells in the stencil
    double cells = 0;
    /// Average number of segments visited around each point
    double segments = 0;
};
} // namespace

/// Compute the size of the stencil of `grid`, for a box that is periodic along
/// x or not, and a full or half neighbor list.
static StencilSize stencil_size(const CellGrid& grid, bool periodic_x, bool full) {
    auto size = StencilSize();
    for (const auto& row: grid.rows) {
        auto width = static_cast<double>(row.dx_max - row.dx_min + 1);
        size.cells += width;

        // A row crossing the periodic boundary along x is split in multiple
        // segments, on average `(width - 1) / n_cells_x` more than one.
        size.segments += 1.0;
        if (periodic_x) {
            size.segments += (width - 1.0) / static_cast<double>(grid.n_cells[0]);
        }
    }

    if (full) {
        // the segment containing the current point is split in two
        size.segments += 1.0;
    }

    return size;
}

/// Pick the cell grid to use for the given box, cutoff and number of points.
static CellGrid pick_grid(const BoundingBox& box, double cutoff, size_t n_points, bool full) {
    // limit memory consumption, and the `O(n_cells)` part of `build()`
    auto max_cells = std::min(
        MAX_NUMBER_OF_CELLS,
        std::max(1.0, static_cast<double>(n_points) * MAX_CELLS_PER_POINT)
    );

    // Pick how many cells to put across one cutoff.
    //
    // Cells one cutoff wide is the textbook choice, but then the search sweeps
    // a 3x3x3 block of them, i.e. (3 * cutoff)^3 of volume, where the cutoff
    // sphere only occupies (4 pi / 3) * cutoff^3 -- a factor of 6.4 more
    // candidate pairs than there are neighbors to find. Splitting each cutoff
    // into `k` cells brings the swept volume down towards the sphere, at the
    // price of visiting more rows of the stencil around every point. We try all
    // values of `k` up to `MAX_CELLS_PER_CUTOFF`, and pick the cheapest one
    // according to a simple cost model.
    //
    // The cost is not always monotonic in `k`: when the box is not much larger
    // than the cutoff, rounding the number of cells can give the same grid for
    // consecutive values of `k`, or a grid only refined in one direction, while
    // larger values of `k` still give a cheaper grid. So we look at all of them
    // instead of stopping at the first one that does not improve the cost.
    auto best_grid = CellGrid();
    auto best_cost = std::numeric_limits<double>::infinity();
    auto previous_n_cells = Vector{0.0, 0.0, 0.0};
    for (int32_t k = 1; k <= MAX_CELLS_PER_CUTOFF; k++) {
        auto n_cells = grid_n_cells(box, cutoff, max_cells, k);
        if (n_cells == previous_n_cells) {
            // Same grid as for the previous `k`, typically because of the cell
            // budget or rounding. There is no need to build it again.
            continue;
        }
        previous_n_cells = n_cells;

        auto grid = make_grid(box, cutoff, n_cells, full);
        auto total_cells = static_cast<double>(grid.n_cells[0] * grid.n_cells[1] * grid.n_cells[2]);
        auto points_per_cell = static_cast<double>(n_points) / total_cells;
        auto non_empty_cells = std::min(total_cells, static_cast<double>(n_points));

        auto stencil = stencil_size(grid, box.periodic(0), full);
        auto candidates = stencil.cells * points_per_cell;
        auto cost = static_cast<double>(n_points) * (candidates + SEGMENT_VISIT_COST * stencil.segments)
                  + non_empty_cells * SEGMENT_SETUP_COST * stencil.segments;

        if (cost < best_cost) {
            best_cost = cost;
            best_grid = std::move(grid);
        }
    }

    return best_grid;
}

CellList::CellList(CellListBuffersCPU& buffers, BoundingBox box, double cutoff, size_t n_points, bool full):
    buffers_(buffers),
    box_(std::move(box)) {

    auto key = CellGridKey();
    key.matrix = box_.matrix();
    key.periodic = {box_.periodic(0), box_.periodic(1), box_.periodic(2)};
    key.distances_between_faces = box_.distances_between_faces();
    key.cutoff = cutoff;
    key.n_points = n_points;
    key.full = full;

    // an empty `grid_key` compares unequal to any key
    if (!(buffers_.grid_key == key)) {
        buffers_.grid = pick_grid(box_, cutoff, n_points, full);
        buffers_.grid_key = key;
    }
}

double CellList::segments_setup_cost() const {
    auto stencil = stencil_size(buffers_.grid, box_.periodic(0), buffers_.grid_key->full);
    return SEGMENT_SETUP_COST * stencil.segments;
}

double CellList::search_cost(size_t n_points) const {
    auto points_per_cell = static_cast<double>(n_points) / static_cast<double>(this->n_cells_total());
    auto stencil = stencil_size(buffers_.grid, box_.periodic(0), buffers_.grid_key->full);
    auto candidates = stencil.cells * points_per_cell;
    return candidates + SEGMENT_VISIT_COST * stencil.segments;
}

void CellList::cell_segments(size_t cell, std::vector<CellSegment>& segments) const {
    segments.clear();

    // local copy, so the compiler knows this does not change in the loops below
    auto n_cells = buffers_.grid.n_cells;

    auto n_cells_x = static_cast<int32_t>(n_cells[0]);
    auto n_cells_y = static_cast<int32_t>(n_cells[1]);
    auto n_cells_z = static_cast<int32_t>(n_cells[2]);

    auto cell_x = static_cast<int32_t>(cell % n_cells[0]);
    auto cell_y = static_cast<int32_t>((cell / n_cells[0]) % n_cells[1]);
    auto cell_z = static_cast<int32_t>(cell / (n_cells[0] * n_cells[1]));

    const auto& matrix = box_.matrix();
    const auto* cell_start = buffers_.cell_start.data();

    auto periodic_x = box_.periodic(0);
    auto periodic_y = box_.periodic(1);
    auto periodic_z = box_.periodic(2);

    for (const auto& row: buffers_.grid.rows) {
        int32_t shift_z = 0;
        int32_t z = cell_z + row.dz;
        if (periodic_z) {
            std::tie(shift_z, z) = divmod(z, n_cells[2]);
        } else if (z < 0 || z >= n_cells_z) {
            continue;
        }

        int32_t shift_y = 0;
        int32_t y = cell_y + row.dy;
        if (periodic_y) {
            std::tie(shift_y, y) = divmod(y, n_cells[1]);
        } else if (y < 0 || y >= n_cells_y) {
            continue;
        }

        auto row_start = static_cast<size_t>(z * n_cells_y + y) * n_cells[0];
        auto shift_yz = Vector{0.0, 0.0, 0.0};
        if (shift_y != 0) {
            shift_yz = shift_yz + Vector{matrix[1]} * static_cast<double>(shift_y);
        }
        if (shift_z != 0) {
            shift_yz = shift_yz + Vector{matrix[2]} * static_cast<double>(shift_z);
        }

        auto x_min = cell_x + row.dx_min;
        auto x_max = cell_x + row.dx_max;
        if (!periodic_x) {
            x_min = std::max(x_min, 0);
            x_max = std::min(x_max, n_cells_x - 1);
        }

        // split the range of cells along x at the periodic boundaries
        auto x = x_min;
        while (x <= x_max) {
            int32_t shift_x = 0;
            int32_t first = x;
            if (periodic_x) {
                std::tie(shift_x, first) = divmod(x, n_cells[0]);
            }
            auto last = std::min(first + (x_max - x), n_cells_x - 1);
            x += last - first + 1;

            auto begin = cell_start[row_start + static_cast<size_t>(first)];
            auto end = cell_start[row_start + static_cast<size_t>(last) + 1];
            if (begin == end) {
                continue;
            }

            auto segment = CellSegment();
            segment.begin = begin;
            segment.end = end;
            segment.shift = (shift_x == 0) ? shift_yz : (shift_yz + Vector{matrix[0]} * static_cast<double>(shift_x));
            segment.cell_shift = CellShift{shift_x, shift_y, shift_z};
            segment.contains_self = (
                row.dy == 0 && row.dz == 0 && shift_x == 0 &&
                first <= cell_x && cell_x <= last
            );
            segments.push_back(segment);
        }
    }
}

std::array<int32_t, 3> CellList::max_segment_shift() const {
    // `cell_segments()` wraps the cell `c + offset` back into the grid for all
    // cells `c` in `[0, n_cells - 1]`, so the most negative shift comes from
    // `c = 0` and the smallest offset, and the most positive one from
    // `c = n_cells - 1` and the largest offset.
    const auto n_cells = buffers_.grid.n_cells;
    auto max_shift = std::array<int32_t, 3>{0, 0, 0};
    for (const auto& row: buffers_.grid.rows) {
        auto min_offset = std::array<int32_t, 3>{row.dx_min, row.dy, row.dz};
        auto max_offset = std::array<int32_t, 3>{row.dx_max, row.dy, row.dz};
        for (size_t d = 0; d < 3; d++) {
            if (!box_.periodic(d)) {
                continue;
            }

            auto last_cell = static_cast<int32_t>(n_cells[d]) - 1;
            auto lowest = std::get<0>(divmod(min_offset[d], n_cells[d]));
            auto highest = std::get<0>(divmod(last_cell + max_offset[d], n_cells[d]));
            max_shift[d] = std::max({max_shift[d], -lowest, highest});
        }
    }
    return max_shift;
}

std::pair<size_t, CellShift> CellList::point_cell(Vector position) const {
    const auto n_cells = buffers_.grid.n_cells;
    auto fractional = box_.cartesian_to_fractional(position);

    // find the cell in which this point should go
    auto cell_index = std::array<int32_t, 3>{
        static_cast<int32_t>(std::floor(fractional[0] * static_cast<double>(n_cells[0]))),
        static_cast<int32_t>(std::floor(fractional[1] * static_cast<double>(n_cells[1]))),
        static_cast<int32_t>(std::floor(fractional[2] * static_cast<double>(n_cells[2]))),
    };

    // deal with pbc by wrapping the point inside if it was outside of the cell
    auto [shift, remainder] = divmod(cell_index, n_cells);
    for (size_t spatial = 0; spatial < 3; spatial++) {
        assert(box_.periodic(spatial) || shift[spatial] == 0);
    }

    auto linear = (n_cells[0] * n_cells[1] * static_cast<size_t>(remainder[2]))
                + (n_cells[0] * static_cast<size_t>(remainder[1]))
                + static_cast<size_t>(remainder[0]);
    return {linear, CellShift(shift)};
}

void CellList::build(const Vector* points, size_t n_points, size_t n_threads) {
    auto& pool = ThreadPool::global();
    auto n_cells = n_cells_total();

    if (n_points < MIN_PARALLEL_BUILD) {
        n_threads = 1;
    }

    // Find the cell containing each point
    buffers_.point_cell.resize(n_points);
    buffers_.point_shift.resize(n_points);
    constexpr size_t POINTS_PER_TASK = 4096;
    auto n_tasks = (n_points + POINTS_PER_TASK - 1) / POINTS_PER_TASK;
    pool.run(n_threads, n_tasks, Scheduling::dynamic(1), [&](size_t task, size_t) {
        auto begin = task * POINTS_PER_TASK;
        auto end = std::min(n_points, begin + POINTS_PER_TASK);
        for (size_t i = begin; i < end; i++) {
            auto [cell, shift] = this->point_cell(points[i]);
            buffers_.point_cell[i] = static_cast<uint32_t>(cell);
            buffers_.point_shift[i] = shift;
        }
    });

    // Then sort the points by cell with a counting sort. Each thread takes
    // care of a range of cells, and looks at all points to find the ones in
    // its range. This keeps the points in their original order inside each
    // cell, regardless of how many threads are used.
    auto n_ranges = n_threads;
    buffers_.cell_start.assign(n_cells + 1, 0);
    buffers_.partial_sums.assign(n_ranges + 1, 0);
    auto* cell_start = buffers_.cell_start.data();
    const auto* point_cell = buffers_.point_cell.data();

    // count the number of points per cell, storing the count of cell `c` in
    // `cell_start[c + 1]`
    pool.run(n_threads, n_ranges, Scheduling::dynamic(1), [&](size_t range, size_t) {
        auto first_cell = range * n_cells / n_ranges;
        auto last_cell = (range + 1) * n_cells / n_ranges;
        if (n_ranges == 1) {
            for (size_t i = 0; i < n_points; i++) {
                cell_start[point_cell[i] + 1] += 1;
            }
        } else {
            for (size_t i = 0; i < n_points; i++) {
                auto cell = point_cell[i];
                if (cell >= first_cell && cell < last_cell) {
                    cell_start[cell + 1] += 1;
                }
            }
        }

        size_t sum = 0;
        for (size_t cell = first_cell; cell < last_cell; cell++) {
            sum += cell_start[cell + 1];
        }
        buffers_.partial_sums[range + 1] = sum;
    });

    for (size_t range = 0; range < n_ranges; range++) {
        buffers_.partial_sums[range + 1] += buffers_.partial_sums[range];
    }

    buffers_.original_index.resize(n_points);
    buffers_.sorted_shifts.resize(n_points);
    buffers_.sorted_x.resize(n_points);
    buffers_.sorted_y.resize(n_points);
    buffers_.sorted_z.resize(n_points);

    // prefix sum of the counts to get the start of each cell, then scatter
    // the points into their place.
    pool.run(n_threads, n_ranges, Scheduling::dynamic(1), [&](size_t range, size_t) {
        auto first_cell = range * n_cells / n_ranges;
        auto last_cell = (range + 1) * n_cells / n_ranges;

        auto running = buffers_.partial_sums[range];
        for (size_t cell = first_cell; cell < last_cell; cell++) {
            // `cell_start[cell + 1]` contains the count of `cell`, and we want
            // to replace it with the start of `cell`, which is then updated as
            // the points are added. Once all the points of `cell` are there,
            // this contains the start of `cell + 1`.
            auto count = cell_start[cell + 1];
            cell_start[cell + 1] = running;
            running += count;
        }

        auto scatter = [&](size_t i) {
            auto cell = point_cell[i];
            auto sorted = cell_start[cell + 1];
            cell_start[cell + 1] += 1;

            const auto& shift = buffers_.point_shift[i];
            auto wrapped = points[i] - shift.cartesian(box_);
            buffers_.original_index[sorted] = i;
            buffers_.sorted_shifts[sorted] = shift;
            buffers_.sorted_x[sorted] = wrapped[0];
            buffers_.sorted_y[sorted] = wrapped[1];
            buffers_.sorted_z[sorted] = wrapped[2];
        };

        if (n_ranges == 1) {
            for (size_t i = 0; i < n_points; i++) {
                scatter(i);
            }
        } else {
            for (size_t i = 0; i < n_points; i++) {
                auto cell = point_cell[i];
                if (cell >= first_cell && cell < last_cell) {
                    scatter(i);
                }
            }
        }
    });

    assert(cell_start[0] == 0 && cell_start[n_cells] == n_points);
}

/* ========================================================================== */

template <typename scalar_t, size_t N>
using array_ptr = scalar_t (*)[N];

template <typename scalar_t, size_t N>
static array_ptr<scalar_t, N> alloc(array_ptr<scalar_t, N> ptr, size_t size, size_t new_size) {
    auto* new_ptr = reinterpret_cast<scalar_t(*)[N]>(std::realloc(ptr, new_size * sizeof(scalar_t[N])));

    if (new_ptr == nullptr) {
        return nullptr;
    }

#ifndef NDEBUG
    // initialize with a bit pattern that maps to NaN for double
    std::memset(new_ptr + size, 0b11111111, (new_size - size) * sizeof(scalar_t[N]));
#endif

    return new_ptr;
}

template <typename scalar_t>
static scalar_t* alloc(scalar_t* ptr, size_t size, size_t new_size) {
    auto* new_ptr = reinterpret_cast<scalar_t*>(std::realloc(ptr, new_size * sizeof(scalar_t)));

    if (new_ptr == nullptr) {
        return nullptr;
    }

#ifndef NDEBUG
    // initialize with a bit pattern that maps to NaN for double
    std::memset(new_ptr + size, 0b11111111, (new_size - size) * sizeof(scalar_t));
#endif

    return new_ptr;
}

void GrowableNeighborList::grow(size_t new_size) {
    assert(this->neighbors.device.type == VesinCPU);

    if (new_size <= this->capacity) {
        return;
    }

    if (options.pre_allocated_outputs) {
        throw pre_allocated_too_small(this->capacity, new_size);
    }

    auto* new_pairs = alloc<size_t, 2>(neighbors.pairs, neighbors.length, new_size);

    int32_t (*new_shifts)[3] = nullptr;
    if (options.return_shifts) {
        new_shifts = alloc<int32_t, 3>(neighbors.shifts, neighbors.length, new_size);
    }

    double* new_distances = nullptr;
    if (options.return_distances) {
        new_distances = alloc<double>(neighbors.distances, neighbors.length, new_size);
    }

    double (*new_vectors)[3] = nullptr;
    if (options.return_vectors) {
        new_vectors = alloc<double, 3>(neighbors.vectors, neighbors.length, new_size);
    }

    if (
        (new_pairs == nullptr) ||
        (options.return_shifts && new_shifts == nullptr) ||
        (options.return_distances && new_distances == nullptr) ||
        (options.return_vectors && new_vectors == nullptr)
    ) {
        std::free(new_pairs);
        std::free(new_shifts);
        std::free(new_distances);
        std::free(new_vectors);
        throw std::runtime_error("could not allocate memory for growing neighbor list");
    }

    this->neighbors.pairs = new_pairs;
    this->neighbors.shifts = new_shifts;
    this->neighbors.distances = new_distances;
    this->neighbors.vectors = new_vectors;

    this->capacity = new_size;
}

void GrowableNeighborList::reset() {
    if (this->options.pre_allocated_outputs) {
        // the arrays belong to the caller, we only use them
        this->neighbors.length = 0;
        return;
    }

#ifndef NDEBUG
    // `length` can come from a previous calculation with pre-allocated outputs,
    // so we also limit this to the arrays we allocated
    auto size = std::min(this->neighbors.length, this->capacity);
    // set all allocated data to a bit pattern that maps to NaN for double.
    // `pairs` is still null if no pair was ever stored, and passing a null
    // pointer to `memset` is undefined even for a size of zero.
    if (this->neighbors.pairs != nullptr) {
        std::memset(this->neighbors.pairs, 0b11111111, size * sizeof(size_t[2]));
    }

    if (this->neighbors.shifts != nullptr) {
        std::memset(this->neighbors.shifts, 0b11111111, size * sizeof(int32_t[3]));
    }

    if (this->neighbors.distances != nullptr) {
        std::memset(this->neighbors.distances, 0b11111111, size * sizeof(double));
    }

    if (this->neighbors.vectors != nullptr) {
        std::memset(this->neighbors.vectors, 0b11111111, size * sizeof(double[3]));
    }
#endif

    // reset length (but keep the capacity where it's at)
    this->neighbors.length = 0;

    // allocate/deallocate pointers as required
    auto* shifts = this->neighbors.shifts;
    if (this->options.return_shifts && shifts == nullptr) {
        shifts = alloc<int32_t, 3>(shifts, 0, capacity);
    } else if (!this->options.return_shifts && shifts != nullptr) {
        std::free(shifts);
        shifts = nullptr;
    }

    auto* distances = this->neighbors.distances;
    if (this->options.return_distances && distances == nullptr) {
        distances = alloc<double>(distances, 0, capacity);
    } else if (!this->options.return_distances && distances != nullptr) {
        std::free(distances);
        distances = nullptr;
    }

    auto* vectors = this->neighbors.vectors;
    if (this->options.return_vectors && vectors == nullptr) {
        vectors = alloc<double, 3>(vectors, 0, capacity);
    } else if (!this->options.return_vectors && vectors != nullptr) {
        std::free(vectors);
        vectors = nullptr;
    }

    this->neighbors.shifts = shifts;
    this->neighbors.distances = distances;
    this->neighbors.vectors = vectors;
}
