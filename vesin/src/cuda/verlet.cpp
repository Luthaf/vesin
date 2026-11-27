#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include <algorithm>
#include <stdexcept>

#include <gpulite/gpulite.hpp>

#include "./bruteforce.hpp"
#include "./cell_list.hpp"
#include "./extra_data.hpp"
#include "./neighbors.hpp"
#include "./padding.hpp"
#include "./pick_algo.hpp"
#include "./scan.hpp"
#include "./verlet.hpp"

#include "kernels/bruteforce.cuh"

using namespace vesin::cuda;

#include "kernels/verlet.cuh"
const uint8_t CUDA_VERLET_HEX[] = {
#include "generated/kernels/verlet.cu.inc"
};
static const char* CUDA_VERLET_CODE = reinterpret_cast<const char*>(CUDA_VERLET_HEX);

/// Compile (or fetch from cache) an NVRTC kernel from the embedded
/// kernels/verlet.cu source
#define VESIN_VERLET_KERNEL(factory, name) \
    factory.create<decltype(name)>(#name, CUDA_VERLET_CODE, "verlet.cu", {"-std=c++17", "-default-device"})

static double corner_point_displacements(
    const double h_box[9],
    const double h_ref_box[9]
) {
    double delta1 = 0.0;
    double delta2 = 0.0;
    for (size_t i = 0; i < 8; i++) {
        const double b0 = ((i & 1) != 0) ? 1.0 : 0.0;
        const double b1 = ((i & 2) != 0) ? 1.0 : 0.0;
        const double b2 = ((i & 4) != 0) ? 1.0 : 0.0;
        double delta = 0.0;
        for (size_t j = 0; j < 3; j++) {
            double c = h_box[j] * b0 + h_box[j + 3] * b1 + h_box[j + 6] * b2;
            double c_ref = h_ref_box[j] * b0 + h_ref_box[j + 3] * b1 + h_ref_box[j + 6] * b2;
            double del = c - c_ref;
            delta += del * del;
        }
        if (delta > delta1) {
            delta2 = delta1;
            delta1 = delta;
        } else if (delta > delta2) {
            delta2 = delta;
        }
    }
    return std::sqrt(delta1) + std::sqrt(delta2);
}

/// Number of threads working on each point when filtering the candidates,
/// see `VESIN_VERLET_FILTER_BLOCK`. More threads per point give more
/// parallelism and larger contiguous loads of the candidates, until most of
/// them have nothing to do because the points have few candidates.
static int32_t filter_lanes(size_t n_points, size_t n_candidates) {
    auto candidates_per_point = static_cast<double>(n_candidates) / static_cast<double>(n_points);

    if (candidates_per_point > 96) {
        return 32;
    } else if (candidates_per_point > 32) {
        return 16;
    } else {
        return 8;
    }
}

VerletCandidatesCUDA::~VerletCandidatesCUDA() {
    // The work using these buffers must be finished at this point, see
    // `vesin::cuda::free_neighbors`
    try {
        GPULITE_CUDART_CALL(cudaFree(this->d_offsets));
        GPULITE_CUDART_CALL(cudaFree(this->d_second));
        GPULITE_CUDART_CALL(cudaFree(this->d_shifts));
    } catch (const std::runtime_error& e) {
        std::cerr << "Error freeing VerletCandidatesCUDA buffers: " << e.what() << std::endl;
    }
}

VerletCandidatesCUDA::VerletCandidatesCUDA(VerletCandidatesCUDA&& other) noexcept:
    VerletCandidatesCUDA() {
    *this = std::move(other);
}

VerletCandidatesCUDA& VerletCandidatesCUDA::operator=(VerletCandidatesCUDA&& other) noexcept {
    if (this != &other) {
        this->~VerletCandidatesCUDA();

        this->length = other.length;
        other.length = 0;

        this->points_capacity = other.points_capacity;
        other.points_capacity = 0;

        this->capacity = other.capacity;
        other.capacity = 0;

        this->d_offsets = other.d_offsets;
        other.d_offsets = nullptr;

        this->d_second = other.d_second;
        other.d_second = nullptr;

        this->d_shifts = other.d_shifts;
        other.d_shifts = nullptr;
    }
    return *this;
}

void VerletCandidatesCUDA::allocate_points(size_t n_points, cudaStream_t stream) {
    if (this->points_capacity < n_points) {
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_offsets, stream));
        this->d_offsets = nullptr;
        this->points_capacity = 0;

        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_offsets, sizeof(int32_t) * n_points, stream));
        this->points_capacity = n_points;
    }
}

void VerletCandidatesCUDA::allocate(size_t n_candidates, cudaStream_t stream) {
    if (this->capacity < n_candidates) {
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_second, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_shifts, stream));
        this->d_second = nullptr;
        this->d_shifts = nullptr;
        this->capacity = 0;

        // Leave some room for the number of candidates to grow a bit in the
        // next rebuilds, like for the output arrays
        auto capacity = n_candidates + std::min(n_candidates / 4, static_cast<size_t>(4096));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_second, sizeof(int32_t) * capacity, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_shifts, sizeof(uint32_t) * capacity, stream));
        this->capacity = capacity;
    }
}

void VerletCandidatesCUDA::free(cudaStream_t stream) {
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_offsets, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_second, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_shifts, stream));

    this->d_offsets = nullptr;
    this->d_second = nullptr;
    this->d_shifts = nullptr;
    this->length = 0;
    this->points_capacity = 0;
    this->capacity = 0;
}

VerletCache::~VerletCache() {
    // The work using these buffers must be finished at this point, see
    // `vesin::cuda::free_neighbors`
    try {
        GPULITE_CUDART_CALL(cudaFree(this->d_ref_points_));
        GPULITE_CUDART_CALL(cudaFree(this->d_rebuild_flag_));
    } catch (const std::runtime_error& e) {
        std::cerr << "Error freeing VerletCache buffers: " << e.what() << std::endl;
    }
}

VerletCache::VerletCache(VerletCache&& other) noexcept:
    VerletCache() {
    *this = std::move(other);
}

VerletCache& VerletCache::operator=(VerletCache&& other) noexcept {
    if (this != &other) {
        try {
            GPULITE_CUDART_CALL(cudaFree(this->d_ref_points_));
            GPULITE_CUDART_CALL(cudaFree(this->d_rebuild_flag_));
        } catch (const std::runtime_error& e) {
            std::cerr << "Error freeing VerletCache buffers: " << e.what() << std::endl;
        }

        this->ref_points_capacity_ = other.ref_points_capacity_;
        other.ref_points_capacity_ = 0;

        this->d_ref_points_ = other.d_ref_points_;
        other.d_ref_points_ = nullptr;

        this->n_ref_points_ = other.n_ref_points_;
        other.n_ref_points_ = 0;

        std::memcpy(this->ref_box_, other.ref_box_, sizeof(double) * 9);
        std::memset(other.ref_box_, 0, sizeof(double) * 9);

        std::memcpy(this->ref_periodic_, other.ref_periodic_, sizeof(bool) * 3);
        std::memset(other.ref_periodic_, 0, sizeof(bool) * 3);

        this->options_ = other.options_;
        other.options_ = VesinOptions();

        this->has_cache_ = other.has_cache_;
        other.has_cache_ = false;

        this->candidates_ = std::move(other.candidates_);

        this->d_rebuild_flag_ = other.d_rebuild_flag_;
        other.d_rebuild_flag_ = nullptr;
    }
    return *this;
}

void VerletCache::free_buffers(cudaStream_t stream) {
    if (this->d_ref_points_ == nullptr && this->d_rebuild_flag_ == nullptr &&
        this->candidates_.points_capacity == 0 && this->candidates_.capacity == 0) {
        // nothing to free, this is called on every calculation without skin
        return;
    }

    this->candidates_.free(stream);
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_ref_points_, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_rebuild_flag_, stream));

    this->d_ref_points_ = nullptr;
    this->d_rebuild_flag_ = nullptr;
    this->ref_points_capacity_ = 0;
    this->n_ref_points_ = 0;
    this->options_ = VesinOptions();
    this->has_cache_ = false;
}

bool VerletCache::options_changed(VesinOptions options) const {
    return this->options_.cutoff != options.cutoff ||
           this->options_.skin != options.skin ||
           this->options_.full != options.full ||
           this->options_.algorithm != options.algorithm;
}

bool VerletCache::box_size_changed(const double h_box[9]) const {
    for (size_t i = 0; i < 9; i++) {
        if (std::abs(this->ref_box_[i] - h_box[i]) > 1e-12) {
            return true;
        }
    }

    return false;
}

bool VerletCache::box_periodic_changed(const bool h_periodic[3]) const {
    for (size_t i = 0; i < 3; i++) {
        if (this->ref_periodic_[i] != h_periodic[i]) {
            return true;
        }
    }

    return false;
}

void VerletCache::allocate_ref_buffers(size_t n_points, cudaStream_t stream) {
    if (this->ref_points_capacity_ < n_points) {
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_ref_points_, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_ref_points_, sizeof(double) * n_points * 3, stream));
        this->ref_points_capacity_ = n_points;
    }

    if (this->d_rebuild_flag_ == nullptr) {
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_rebuild_flag_, sizeof(int32_t), stream));
    }
}

bool VerletCache::needs_rebuild(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    VesinNeighborList& neighbors
) {
    auto* extras = static_cast<CudaNeighborListExtras*>(neighbors.opaque);
    auto* pinned = extras->pinned;

    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        pinned->box, d_box, sizeof(double) * 9, cudaMemcpyDeviceToHost, extras->stream
    ));
    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        pinned->periodic, d_periodic, sizeof(bool) * 3, cudaMemcpyDeviceToHost, extras->stream
    ));
    GPULITE_CUDART_CALL(cudaStreamSynchronize(extras->stream));

    const double* h_box = pinned->box;
    const bool* h_periodic = pinned->periodic;

    if (!this->has_cache_ || this->n_ref_points_ != n_points || this->box_periodic_changed(h_periodic)) {
        return true;
    }

    // When the box changed (e.g. NPT), part of the skin budget is eaten by the
    // affine box deformation. Shrink the per-point displacement threshold by
    // half the corner displacement, and force a rebuild when the box moved too
    // much. The corner displacement uses the full box matrix: non-periodic
    // directions carry no shift, so including them only over-estimates the
    // bound (more rebuilds, never fewer), keeping any mix of periodicity correct.
    double corner_displacement = 0.0;
    if (this->box_size_changed(h_box)) {
        corner_displacement = corner_point_displacements(h_box, this->ref_box_);
        if (corner_displacement >= options.skin) {
            return true;
        }
    }

    auto& factory = gpulite::KernelFactory::instance(neighbors.device.device_id);

    GPULITE_CUDART_CALL(cudaMemsetAsync(this->d_rebuild_flag_, 0, sizeof(int32_t), extras->stream));

    auto* kernel = VESIN_VERLET_KERNEL(factory, check_verlet_displacements);

    size_t threads = 256;
    size_t blocks = (n_points + threads - 1) / threads;

    auto config = gpulite::LaunchConfig();
    config.stream = extras->stream;
    config.gridDim = dim3(std::max(blocks, static_cast<size_t>(1)));
    config.blockDim = dim3(threads);

    double half_threshold = (options.skin - corner_displacement) / 2.0;
    double half_skin_sq = half_threshold * half_threshold;

    kernel->launch(
        config,
        d_points,
        this->d_ref_points_,
        n_points,
        half_skin_sq,
        this->d_rebuild_flag_
    );

    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        &pinned->rebuild, this->d_rebuild_flag_,
        sizeof(int32_t), cudaMemcpyDeviceToHost, extras->stream
    ));
    GPULITE_CUDART_CALL(cudaStreamSynchronize(extras->stream));

    return pinned->rebuild != 0;
}

bool VerletCache::rebuild(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    VesinNeighborList& neighbors
) {
    auto* extras = static_cast<CudaNeighborListExtras*>(neighbors.opaque);
    this->has_cache_ = false;

    // set by `needs_rebuild()`
    double h_box[9];
    bool h_periodic[3];
    std::memcpy(h_box, extras->pinned->box, sizeof(double) * 9);
    std::memcpy(h_periodic, extras->pinned->periodic, sizeof(bool) * 3);

    auto build_options = VesinOptions();
    build_options.cutoff = options.cutoff + options.skin;
    build_options.full = options.full;
    build_options.sorted = true;
    build_options.algorithm = options.algorithm;
    build_options.return_shifts = true;
    build_options.return_distances = false;
    build_options.return_vectors = false;
    build_options.skin = 0.0;

    // Pick the algorithm in the same way as without a Verlet list
    auto compute_volume = options.algorithm == VesinAutoAlgorithm && n_points <= VESIN_MAX_BRUTE_FORCE_POINTS;
    auto box_checks = vesin::cuda::check_box(
        neighbors, d_points, n_points, d_box, d_periodic, build_options.cutoff, compute_volume
    );

    auto success = false;
    if (vesin::cuda::use_cell_list(box_checks, n_points, build_options, neighbors.device.device_id)) {
        success = vesin::cuda::cell_list_candidates(
            d_points,
            n_points,
            d_box,
            d_periodic,
            build_options,
            box_checks.all_periodic,
            neighbors,
            this->candidates_
        );
    } else {
        success = vesin::cuda::brute_force_candidates(
            d_points,
            n_points,
            d_box,
            d_periodic,
            build_options,
            neighbors,
            this->candidates_
        );
    }

    if (!success) {
        return false;
    }

    this->allocate_ref_buffers(n_points, extras->stream);
    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        this->d_ref_points_,
        d_points,
        sizeof(double) * n_points * 3,
        cudaMemcpyDeviceToDevice,
        extras->stream
    ));

    std::memcpy(this->ref_box_, h_box, sizeof(double) * 9);
    std::memcpy(this->ref_periodic_, h_periodic, sizeof(bool) * 3);
    this->n_ref_points_ = n_points;
    this->options_ = options;
    this->has_cache_ = true;

    return true;
}

// The cached candidates list is an over-complete pair list, sorted by first
// index. Each call filters candidates with the exact cutoff and the requested
// shift/vector outputs, using a two-pass count-then-write structure similar to
// `cell_list_neighbors`, which keeps the output sorted.
void VerletCache::filter(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    VesinOptions options,
    VesinNeighborList& neighbors
) const {
    auto* extras = static_cast<CudaNeighborListExtras*>(neighbors.opaque);
    auto& factory = gpulite::KernelFactory::instance(neighbors.device.device_id);

    auto& counts = extras->pair_counts;
    counts.allocate(n_points, extras->stream);

    auto lanes = filter_lanes(n_points, this->candidates_.length);
    auto points_per_block = static_cast<size_t>(VESIN_VERLET_FILTER_BLOCK / lanes);

    auto config = gpulite::LaunchConfig();
    config.stream = extras->stream;
    config.gridDim = dim3((n_points + points_per_block - 1) / points_per_block);
    config.blockDim = dim3(VESIN_VERLET_FILTER_BLOCK);

    auto n_candidates = static_cast<int32_t>(this->candidates_.length);

    // First count the pairs of each point ...
    if (options.padded_to > 0) {
        vesin::cuda::reset_padding_overflow(neighbors);
    }

    auto* count_kernel = VESIN_VERLET_KERNEL(factory, count_verlet_pairs);
    count_kernel->launch(
        config,
        lanes,
        d_points,
        n_points,
        d_box,
        this->candidates_.d_offsets,
        n_candidates,
        this->candidates_.d_second,
        this->candidates_.d_shifts,
        options.cutoff,
        static_cast<int32_t>(options.padded_to),
        extras->d_padding_overflow,
        extras->d_padding_max_neighbors,
        counts.d_counts
    );

    // ... get the write offset of each point ...
    size_t n_pairs = 0;
    if (options.padded_to > 0) {
        // Each point gets exactly `padded_to` slots in the output, the ones not
        // used by actual neighbors are filled with padding when writing the
        // pairs.
        vesin::cuda::check_padding_overflow(neighbors, n_points, options);
        n_pairs = n_points * options.padded_to;
    } else {
        n_pairs = vesin::cuda::pairs_offsets(
            factory, extras->stream, counts, extras->pinned, n_points, counts.d_offsets
        );
    }

    // ... allocate the output buffers, with the same headroom as the cell list ...
    auto extra_pairs = std::min(n_pairs / 4, static_cast<size_t>(4096));
    vesin::cuda::allocate_output_buffers(neighbors, n_pairs, options, extra_pairs);

    // ... and actually write the pairs.
    auto* fill_kernel = VESIN_VERLET_KERNEL(factory, fill_verlet_pairs);
    fill_kernel->launch(
        config,
        lanes,
        d_points,
        n_points,
        d_box,
        this->candidates_.d_offsets,
        n_candidates,
        this->candidates_.d_second,
        this->candidates_.d_shifts,
        options.cutoff,
        options.return_shifts,
        options.return_distances,
        options.return_vectors,
        static_cast<int32_t>(options.padded_to),
        counts.d_offsets,
        neighbors.pairs,
        neighbors.shifts,
        neighbors.distances,
        neighbors.vectors
    );

    neighbors.length = n_pairs;
}

bool VerletCache::run(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    VesinNeighborList& neighbors
) {
    if (this->options_changed(options)) {
        auto* extras = static_cast<CudaNeighborListExtras*>(neighbors.opaque);
        this->free_buffers(extras->stream);
    }

    if (this->needs_rebuild(d_points, n_points, d_box, d_periodic, options, neighbors)) {
        if (!this->rebuild(d_points, n_points, d_box, d_periodic, options, neighbors)) {
            return false;
        }
    }

    this->filter(d_points, n_points, d_box, options, neighbors);
    return true;
}
