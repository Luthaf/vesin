#ifndef VESIN_CUDA_VERLET_HPP
#define VESIN_CUDA_VERLET_HPP

#include <cstdint>

#include <gpulite/gpulite.hpp>

#include "vesin.h"

namespace vesin::cuda {

/// Compact list of candidate pairs for the Verlet list, sorted by first point,
/// see kernels/verlet.cuh for the format.
struct VerletCandidatesCUDA {
    /// Number of candidates
    size_t length = 0;
    /// Allocated size of `d_offsets`
    size_t points_capacity = 0;
    /// Allocated size of `d_second` and `d_shifts`
    size_t capacity = 0;

    /// [points_capacity] index of the first candidate of each point. The
    /// candidates of the last point go until `length`.
    int32_t* d_offsets = nullptr;
    /// [capacity] index of the second point of each candidate
    int32_t* d_second = nullptr;
    /// [capacity] packed periodic shift of each candidate
    uint32_t* d_shifts = nullptr;

    /// Make sure `d_offsets` can hold at least `n_points` entries
    void allocate_points(size_t n_points, cudaStream_t stream);
    /// Make sure `d_second` and `d_shifts` can hold at least `n_candidates`
    /// entries
    void allocate(size_t n_candidates, cudaStream_t stream);
    /// Free all the buffers, in stream order on `stream`
    void free(cudaStream_t stream);

    VerletCandidatesCUDA() = default;
    ~VerletCandidatesCUDA();

    VerletCandidatesCUDA(VerletCandidatesCUDA&& other) noexcept;
    VerletCandidatesCUDA& operator=(VerletCandidatesCUDA&& other) noexcept;

    VerletCandidatesCUDA(const VerletCandidatesCUDA&) = delete;
    VerletCandidatesCUDA& operator=(const VerletCandidatesCUDA&) = delete;
};

/// Verlet cache state. Candidates are generated at cutoff + skin and filtered
/// at the exact cutoff while the reference points remain valid.
class VerletCache {
public:
    VerletCache() = default;
    ~VerletCache();

    VerletCache(VerletCache&& other) noexcept;
    VerletCache& operator=(VerletCache&& other) noexcept;

    VerletCache(const VerletCache&) = delete;
    VerletCache& operator=(const VerletCache&) = delete;

    /// Free all the buffers and the cache, in stream order on `stream`
    void free_buffers(cudaStream_t stream);

    /// Run the verlet calculation, recomputing the cache as needed. Returns
    /// `false` if the candidates can not be cached for this system, in which
    /// case the neighbors have to be computed directly.
    bool run(
        const double (*points)[3],
        size_t n_points,
        const double box[3][3],
        const bool periodic[3],
        VesinOptions options,
        VesinNeighborList& neighbors
    );

private:
    // reference values for points/box/periodic, used to create the cache and
    // check its validity
    size_t ref_points_capacity_ = 0; // allocated capacity for d_ref_points
    double* d_ref_points_ = nullptr; // [n_ref_points * 3]
    size_t n_ref_points_ = 0;
    double ref_box_[9] = {0.0};
    bool ref_periodic_[3] = {false, false, false};

    VesinOptions options_;
    bool has_cache_ = false;
    /// Over-complete candidate list generated at `cutoff + skin`.
    VerletCandidatesCUDA candidates_;
    // cached allocation for rebuild_flag
    int32_t* d_rebuild_flag_ = nullptr;

    /// Did the options changed since the cache was built?
    bool options_changed(VesinOptions options) const;
    /// Did the box size/shape change since the cache was built?
    bool box_size_changed(const double h_box[9]) const;
    /// Did the periodicity change since the cache was built?
    bool box_periodic_changed(const bool h_periodic[3]) const;
    /// Allocate the buffer for reference data
    void allocate_ref_buffers(size_t n_points, cudaStream_t stream);

    /// Check if the candidates have to be re-computed for these points and
    /// box. This copies the box and periodicity to the pinned memory of
    /// `neighbors`, where `rebuild()` uses them.
    bool needs_rebuild(const double (*points)[3], size_t n_points, const double box[3][3], const bool periodic[3], VesinOptions options, VesinNeighborList& neighbors);
    /// Build the candidates at `cutoff + skin`. Returns `false` if the
    /// candidates can not be cached, in which case the neighbors have to be
    /// computed directly.
    bool rebuild(const double (*points)[3], size_t n_points, const double box[3][3], const bool periodic[3], VesinOptions options, VesinNeighborList& neighbors);
    /// Filter the cached candidates at the exact cutoff, writing the pairs to
    /// `neighbors`. The output is sorted by construction.
    void filter(const double (*points)[3], size_t n_points, const double box[3][3], VesinOptions options, VesinNeighborList& neighbors) const;
};

} // namespace vesin::cuda


#endif // VESIN_CUDA_VERLET_HPP
