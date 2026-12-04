#ifndef VESIN_CUDA_VERLET_CUH
#define VESIN_CUDA_VERLET_CUH

#include <cstddef>

#include "integer.cuh"

// The Verlet list stores its candidate pairs in a compact form, sorted by first
// point (like a CSR matrix): the candidates of point `i` start at
// `candidate_offsets[i]`, and for each candidate `k`, `candidate_second[k]` is
// the index of the second point and `candidate_shifts[k]` the periodic shift of
// the pair, packed in a single integer with `pack_shift`. The candidates are
// created by `fill_candidates_cell_list` in cell_list.cu, or by
// `fill_candidates_brute_force` in bruteforce.cu.

// Number of bits used for each component of a packed shift, we need to fit the
// three shifts in a single 32-bit integer, so we can use at most 10 bits per
// component.
#define VESIN_PACKED_SHIFT_BITS 10
// Packed shifts components must be in `[-VESIN_MAX_PACKED_SHIFT, VESIN_MAX_PACKED_SHIFT]`
#define VESIN_MAX_PACKED_SHIFT ((1 << (VESIN_PACKED_SHIFT_BITS - 1)) - 1)

// The functions below have no execution space annotation, so that they can be
// used in both host and device code (the kernels are compiled with
// `-default-device`).

/// Can this shift be packed with `pack_shift`?
inline bool can_pack_shift(int32 x, int32 y, int32 z) {
    return -VESIN_MAX_PACKED_SHIFT <= x && x <= VESIN_MAX_PACKED_SHIFT
        && -VESIN_MAX_PACKED_SHIFT <= y && y <= VESIN_MAX_PACKED_SHIFT
        && -VESIN_MAX_PACKED_SHIFT <= z && z <= VESIN_MAX_PACKED_SHIFT;
}

/// Pack a shift in a single integer. All the components must be in
/// `[-VESIN_MAX_PACKED_SHIFT, VESIN_MAX_PACKED_SHIFT]`.
inline uint32 pack_shift(int32 x, int32 y, int32 z) {
    const uint32 mask = (1U << VESIN_PACKED_SHIFT_BITS) - 1U;
    return (static_cast<uint32>(x + VESIN_MAX_PACKED_SHIFT) & mask)
         | ((static_cast<uint32>(y + VESIN_MAX_PACKED_SHIFT) & mask) << VESIN_PACKED_SHIFT_BITS)
         | ((static_cast<uint32>(z + VESIN_MAX_PACKED_SHIFT) & mask) << (2 * VESIN_PACKED_SHIFT_BITS));
}

/// Unpack a shift created with `pack_shift`
inline void unpack_shift(uint32 packed, int32& x, int32& y, int32& z) {
    const uint32 mask = (1U << VESIN_PACKED_SHIFT_BITS) - 1U;
    x = static_cast<int32>(packed & mask) - VESIN_MAX_PACKED_SHIFT;
    y = static_cast<int32>((packed >> VESIN_PACKED_SHIFT_BITS) & mask) - VESIN_MAX_PACKED_SHIFT;
    z = static_cast<int32>((packed >> (2 * VESIN_PACKED_SHIFT_BITS)) & mask) - VESIN_MAX_PACKED_SHIFT;
}

// Block size for the kernels filtering the candidates. These kernels put
// `lanes` consecutive threads on each point, where `lanes` must divide 32.
#define VESIN_VERLET_FILTER_BLOCK 256

// Block size for `check_verlet_rebuild`
#define VESIN_VERLET_CHECK_BLOCK 256

// Check if the candidates have to be re-created, setting `rebuild_flag` to 1
// if this is the case. This happens when the periodicity changed, or when any
// point might have moved by more than half the skin relative to the other
// points since the candidates were created, accounting for the deformation of
// the box (`box` and `ref_box` are 3x3 matrices). This must be launched with
// `VESIN_VERLET_CHECK_BLOCK` threads per block.
__global__ void check_verlet_rebuild(
    const double (*points)[3],
    const double* ref_points,
    size_t n_points,
    const double* box,
    const double* ref_box,
    const bool* periodic,
    const bool* ref_periodic,
    double skin,
    int32* rebuild_flag
);

// First pass of the filter: count the candidates of each point within the
// cutoff, storing them in `counts`.
__global__ void count_verlet_pairs(
    int32 lanes,
    const double (*points)[3],
    size_t n_points,
    const double box[3][3],
    const int32* candidate_offsets,
    int32 n_candidates,
    const int32* candidate_second,
    const uint32* candidate_shifts,
    double cutoff,
    int32 padded_to,
    int32* padding_overflow,
    int32* padding_max_neighbors,
    int32* counts
);

// Second pass of the filter: write the candidates within the cutoff to the
// output arrays, starting at `write_offsets[i]` for point `i` (or at
// `i * padded_to` with padding).
__global__ void fill_verlet_pairs(
    int32 lanes,
    const double (*points)[3],
    size_t n_points,
    const double box[3][3],
    const int32* candidate_offsets,
    int32 n_candidates,
    const int32* candidate_second,
    const uint32* candidate_shifts,
    double cutoff,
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

#endif // VESIN_CUDA_VERLET_CUH
