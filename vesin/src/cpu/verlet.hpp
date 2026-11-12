#ifndef VESIN_CPU_VERLET_HPP
#define VESIN_CPU_VERLET_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "vesin.h"

#include "./types.hpp"

namespace vesin::cpu {

struct CellListBuffersCPU;

/// Compact list of candidate pairs for the Verlet list, sorted by first point.
///
/// The candidates with point `i` as their first point are stored in
/// `[offsets[i], offsets[i + 1])`. For each candidate `k`, `second[k]` is the
/// index of the second point and `shifts[k]` the periodic shift of the pair,
/// packed in a single integer with `pack_shift`.
struct VerletCandidates {
    std::vector<size_t> offsets;
    std::vector<uint32_t> second;
    std::vector<uint32_t> shifts;

    /// Number of bits used for each component of a packed shift
    static constexpr int32_t SHIFT_BITS = 10;
    /// Packed shifts components must be in `[-MAX_SHIFT, MAX_SHIFT]`
    static constexpr int32_t MAX_SHIFT = (1 << (SHIFT_BITS - 1)) - 1;

    /// Can this shift be stored with `pack_shift`?
    static bool can_pack(const CellShift& shift) {
        return std::abs(shift[0]) <= MAX_SHIFT && std::abs(shift[1]) <= MAX_SHIFT && std::abs(shift[2]) <= MAX_SHIFT;
    }

    /// Pack a shift in a single integer, the shift must satisfy `can_pack()`
    static uint32_t pack_shift(const CellShift& shift) {
        constexpr uint32_t MASK = (uint32_t(1) << SHIFT_BITS) - 1;
        return (static_cast<uint32_t>(shift[0] + MAX_SHIFT) & MASK)
             | ((static_cast<uint32_t>(shift[1] + MAX_SHIFT) & MASK) << SHIFT_BITS)
             | ((static_cast<uint32_t>(shift[2] + MAX_SHIFT) & MASK) << (2 * SHIFT_BITS));
    }

    /// Unpack a shift created with `pack_shift`
    static CellShift unpack_shift(uint32_t packed) {
        constexpr uint32_t MASK = (uint32_t(1) << SHIFT_BITS) - 1;
        return CellShift(
            static_cast<int32_t>(packed & MASK) - MAX_SHIFT,
            static_cast<int32_t>((packed >> SHIFT_BITS) & MASK) - MAX_SHIFT,
            static_cast<int32_t>((packed >> (2 * SHIFT_BITS)) & MASK) - MAX_SHIFT
        );
    }
};

/// Compute all the pairs within `options.cutoff` with the cell list, storing
/// them in `candidates`. Returns `false` if some of the pairs could not be
/// represented in `VerletCandidates` (more than 2^32 points, or very large
/// periodic shifts), in which case `candidates` is invalid. This is checked
/// before searching for pairs, so returning `false` is cheap.
bool cell_list_candidates(
    const Vector* points,
    size_t n_points,
    BoundingBox box,
    VesinOptions options,
    CellListBuffersCPU& buffers,
    VerletCandidates& candidates
);

/// All reusable allocations and persistent state for the Verlet neighbor list,
/// stored separately from `VerletList` so they persist across cache
/// invalidations and are reused across calls.
struct VerletBuffersCPU {
    VerletBuffersCPU() = default;
    ~VerletBuffersCPU() = default;

    VerletBuffersCPU(const VerletBuffersCPU&) = delete;
    VerletBuffersCPU& operator=(const VerletBuffersCPU&) = delete;
    VerletBuffersCPU(VerletBuffersCPU&&) = delete;
    VerletBuffersCPU& operator=(VerletBuffersCPU&&) = delete;

    /// Options used to build the current cache.
    VesinOptions options;

    /// Whether a usable cache is currently available.
    bool has_cache = false;

    /// Over-complete candidate list generated at `cutoff + skin`.
    VerletCandidates candidates;

    /// Reference points at the time the candidates were built.
    std::vector<Vector> ref_points;
    /// Box matrix used for candidate generation and displacement validation.
    Matrix ref_matrix;
    /// Periodicity flags for the cached box.
    std::array<bool, 3> ref_periodic;

    /// Scratch buffer containing the number of pairs for each point, then
    /// (after a prefix sum) the corresponding offset in the output.
    std::vector<size_t> pair_offsets;
    /// Scratch buffer for the parallel prefix sum
    std::vector<size_t> partial_sums;
};

/// On-CPU Verlet neighbor list.
///
/// This class is a lightweight wrapper around a `VerletBuffersCPU` reference,
/// providing the cache-management logic (rebuild validation) and the
/// two-pass parallel filter. It is designed to be constructed per-call,
/// like `CellList`, while the buffers persist in `ExtraDataCpu`.
struct VerletList {
    /// Construct a Verlet list operating on the given `buffers`.
    VerletList(VerletBuffersCPU& buffers) : buffers_(buffers) {}
    ~VerletList() = default;

    VerletList(const VerletList&) = delete;
    VerletList& operator=(const VerletList&) = delete;
    VerletList(VerletList&&) = delete;
    VerletList& operator=(VerletList&&) = delete;

    /// Copy options relevant to cache reuse from the user options.
    ///
    /// If the cache-driving options changed (cutoff, skin, full-list flag),
    /// clear existing cached candidates.
    void set_options(VesinOptions options);

    /// Return `true` if the cache should be rebuilt for the current `points`.
    bool needs_rebuild(
        const Vector* points,
        size_t n_points,
        const BoundingBox& box
    ) const;

    /// Build the over-complete candidate list at `cutoff + skin`. Returns
    /// `false` if the candidates can not be cached, in which case the
    /// neighbors have to be computed directly.
    bool rebuild(
        const Vector* points,
        size_t n_points,
        const BoundingBox& box,
        CellListBuffersCPU& cell_buffers
    );

    /// Filter cached candidates at the exact user cutoff for the current
    /// `points`.
    void filter(
        const Vector* points,
        const BoundingBox& box,
        VesinOptions options,
        VesinNeighborList& neighbors,
        size_t& output_capacity
    );

private:
    /// Release candidate buffers and reset cache metadata.
    void clear_candidates();

    VerletBuffersCPU& buffers_;
};

} // namespace vesin::cpu


#endif
