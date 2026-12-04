#include <cassert>
#include <cstdint>
#include <cstdlib>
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
#include "./utils.hpp"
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

/// How the work is split between threads when filtering the candidates, see
/// `VESIN_VERLET_FILTER_BLOCK`.
struct FilterLayout {
    /// Number of threads working together on each segment
    int32_t lanes;
    /// Number of segments in the candidates of each point
    int32_t segments;

    size_t groups_per_block() const {
        return static_cast<size_t>(VESIN_VERLET_FILTER_BLOCK / this->lanes);
    }
};

static FilterLayout filter_layout(size_t n_points, size_t n_candidates, int32_t n_multiprocessors) {
    auto candidates_per_point = static_cast<double>(n_candidates) / static_cast<double>(n_points);

    // More threads per point give more parallelism and larger contiguous loads
    // of the candidates, until most of them have nothing to do because the
    // points have few candidates.
    auto layout = FilterLayout{8, 1};
    if (candidates_per_point > 96) {
        layout.lanes = 32;
    } else if (candidates_per_point > 32) {
        layout.lanes = 16;
    }

    // With only one segment per point, small systems only use a small part of
    // the GPU, and each thread loops over many candidates, which makes the
    // filter take much longer than with one thread per candidate. Split the
    // candidates of each point to get enough threads to fill the GPU, while
    // still giving a couple of candidates to each thread.
    constexpr double MIN_CANDIDATES_PER_THREAD = 2.0;
    auto target_threads = static_cast<double>(n_multiprocessors) * 1024.0;
    auto threads = static_cast<double>(n_points) * layout.lanes;
    if (threads < target_threads) {
        auto max_segments = std::ceil(candidates_per_point / (MIN_CANDIDATES_PER_THREAD * layout.lanes));
        auto segments = std::min(std::ceil(target_threads / threads), max_segments);
        layout.segments = static_cast<int32_t>(std::max(segments, 1.0));
    }

    return layout;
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
        GPULITE_CUDART_CALL(cudaFree(this->d_ref_box_));
        GPULITE_CUDART_CALL(cudaFree(this->d_ref_periodic_));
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
            GPULITE_CUDART_CALL(cudaFree(this->d_ref_box_));
            GPULITE_CUDART_CALL(cudaFree(this->d_ref_periodic_));
        } catch (const std::runtime_error& e) {
            std::cerr << "Error freeing VerletCache buffers: " << e.what() << std::endl;
        }

        this->ref_points_capacity_ = other.ref_points_capacity_;
        other.ref_points_capacity_ = 0;

        this->d_ref_points_ = other.d_ref_points_;
        other.d_ref_points_ = nullptr;

        this->n_ref_points_ = other.n_ref_points_;
        other.n_ref_points_ = 0;

        this->d_ref_box_ = other.d_ref_box_;
        other.d_ref_box_ = nullptr;

        this->d_ref_periodic_ = other.d_ref_periodic_;
        other.d_ref_periodic_ = nullptr;

        this->options_ = other.options_;
        other.options_ = VesinOptions();

        this->has_cache_ = other.has_cache_;
        other.has_cache_ = false;

        this->candidates_ = std::move(other.candidates_);
    }
    return *this;
}

void VerletCache::free_buffers(cudaStream_t stream) {
    if (this->d_ref_points_ == nullptr && this->d_ref_box_ == nullptr &&
        this->candidates_.points_capacity == 0 && this->candidates_.capacity == 0) {
        // nothing to free, this is called on every calculation without skin
        return;
    }

    this->candidates_.free(stream);
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_ref_points_, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_ref_box_, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_ref_periodic_, stream));

    this->d_ref_points_ = nullptr;
    this->d_ref_box_ = nullptr;
    this->d_ref_periodic_ = nullptr;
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

void VerletCache::allocate_ref_buffers(size_t n_points, cudaStream_t stream) {
    if (this->ref_points_capacity_ < n_points) {
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_ref_points_, stream));
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_ref_points_, sizeof(double) * n_points * 3, stream));
        this->ref_points_capacity_ = n_points;
    }

    if (this->d_ref_box_ == nullptr) {
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_ref_box_, sizeof(double) * 9, stream));
    }

    if (this->d_ref_periodic_ == nullptr) {
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_ref_periodic_, sizeof(bool) * 3, stream));
    }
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
    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        this->d_ref_box_, d_box, sizeof(double) * 9, cudaMemcpyDeviceToDevice, extras->stream
    ));
    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        this->d_ref_periodic_, d_periodic, sizeof(bool) * 3, cudaMemcpyDeviceToDevice, extras->stream
    ));

    this->n_ref_points_ = n_points;
    this->options_ = options;
    this->has_cache_ = true;

    return true;
}

// The cached candidates list is an over-complete pair list, sorted by first
// index. Each call filters candidates with the exact cutoff and the requested
// shift/vector outputs, using a two-pass count-then-write structure similar to
// `cell_list_neighbors`, which keeps the output sorted.
bool VerletCache::filter(
    const double (*d_points)[3],
    size_t n_points,
    const double d_box[3][3],
    const bool d_periodic[3],
    VesinOptions options,
    VesinNeighborList& neighbors,
    bool check_rebuild
) const {
    auto* extras = static_cast<CudaNeighborListExtras*>(neighbors.opaque);
    auto& factory = gpulite::KernelFactory::instance(neighbors.device.device_id);
    auto n_multiprocessors = vesin::cuda::multiprocessor_count(neighbors.device.device_id);

    // The counts below are only valid if the candidates still are, but they
    // only read memory that is valid for the current points: the caller checks
    // that the number of points did not change.
    assert(this->has_cache_ && this->n_ref_points_ == n_points);

    if (check_rebuild) {
        // The kernel writes the flag directly to pinned memory, and only ever
        // sets it to 1, so it has to start at 0. Nothing else on the device
        // uses this field, so it can be reset from the host.
        extras->pinned->rebuild = 0;

        auto check_config = gpulite::LaunchConfig();
        check_config.stream = extras->stream;
        check_config.gridDim = dim3((n_points + VESIN_VERLET_CHECK_BLOCK - 1) / VESIN_VERLET_CHECK_BLOCK);
        check_config.blockDim = dim3(VESIN_VERLET_CHECK_BLOCK);

        auto* check_kernel = VESIN_VERLET_KERNEL(factory, check_verlet_rebuild);
        check_kernel->launch(
            check_config,
            d_points,
            this->d_ref_points_,
            n_points,
            reinterpret_cast<const double*>(d_box),
            static_cast<const double*>(this->d_ref_box_),
            d_periodic,
            static_cast<const bool*>(this->d_ref_periodic_),
            options.skin,
            &extras->pinned->rebuild
        );
    }

    auto layout = filter_layout(n_points, this->candidates_.length, n_multiprocessors);
    auto n_groups = n_points * static_cast<size_t>(layout.segments);

    auto& counts = extras->pair_counts;
    counts.allocate(n_groups, extras->stream);

    auto config = gpulite::LaunchConfig();
    config.stream = extras->stream;
    config.gridDim = dim3((n_groups + layout.groups_per_block() - 1) / layout.groups_per_block());
    config.blockDim = dim3(VESIN_VERLET_FILTER_BLOCK);

    auto n_candidates = static_cast<int32_t>(this->candidates_.length);

    // First count the pairs of each segment ...
    int32_t* d_point_counts = nullptr;
    if (options.padded_to > 0) {
        vesin::cuda::reset_padding_overflow(neighbors);
        if (layout.segments > 1) {
            // the kernel needs the total number of pairs of each point to
            // check for overflow
            if (extras->pairs_per_point_capacity < n_points) {
                GPULITE_CUDART_CALL(cudaFreeAsync(extras->d_pairs_per_point, extras->stream));
                extras->d_pairs_per_point = nullptr;
                extras->pairs_per_point_capacity = 0;

                GPULITE_CUDART_CALL(cudaMallocAsync((void**)&extras->d_pairs_per_point, sizeof(int32_t) * n_points, extras->stream));
                extras->pairs_per_point_capacity = n_points;
            }
            d_point_counts = extras->d_pairs_per_point;
            GPULITE_CUDART_CALL(cudaMemsetAsync(d_point_counts, 0, sizeof(int32_t) * n_points, extras->stream));
        }
    }

    auto* count_kernel = VESIN_VERLET_KERNEL(factory, count_verlet_pairs);
    count_kernel->launch(
        config,
        layout.lanes,
        layout.segments,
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
        d_point_counts,
        counts.d_counts
    );

    // ... get the write offset of each segment ...
    if (options.padded_to > 0) {
        // Each point gets exactly `padded_to` slots in the output, the ones not
        // used by actual neighbors are filled with padding when writing the
        // pairs. With multiple segments, we still need the offsets of the
        // segments inside each point.
        if (layout.segments > 1) {
            counts.scan(factory, extras->stream, n_groups, counts.d_offsets);
        }
        vesin::cuda::start_padding_overflow_check(neighbors);
    } else {
        vesin::cuda::start_pairs_offsets(
            factory, extras, counts, n_groups, counts.d_offsets
        );
    }

    GPULITE_CUDART_CALL(cudaStreamSynchronize(extras->stream));

    if (check_rebuild && extras->pinned->rebuild != 0) {
        return false;
    }

    size_t n_pairs = 0;
    if (options.padded_to > 0) {
        vesin::cuda::finish_padding_overflow_check(neighbors, n_points, options);
        n_pairs = n_points * options.padded_to;
    } else {
        n_pairs = vesin::cuda::finish_pairs_offsets(extras);
    }

    // ... allocate the output buffers, with the same headroom as the cell list ...
    auto extra_pairs = std::min(n_pairs / 4, static_cast<size_t>(4096));
    vesin::cuda::allocate_output_buffers(neighbors, n_pairs, options, extra_pairs);

    // ... and actually write the pairs.
    auto* fill_kernel = VESIN_VERLET_KERNEL(factory, fill_verlet_pairs);
    fill_kernel->launch(
        config,
        layout.lanes,
        layout.segments,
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

    return true;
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

    if (this->has_cache_ && this->n_ref_points_ == n_points) {
        if (this->filter(d_points, n_points, d_box, d_periodic, options, neighbors, /*check_rebuild=*/true)) {
            return true;
        }
    }

    if (!this->rebuild(d_points, n_points, d_box, d_periodic, options, neighbors)) {
        return false;
    }

    // The candidates were just built for these points, so there is no need to
    // check if they are still valid
    this->filter(d_points, n_points, d_box, d_periodic, options, neighbors, /*check_rebuild=*/false);
    return true;
}
