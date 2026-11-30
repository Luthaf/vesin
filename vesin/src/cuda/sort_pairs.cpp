#include <cstdint>
#include <iostream>

#include <limits>
#include <stdexcept>

#include <gpulite/gpulite.hpp>

#include "./extra_data.hpp"
#include "./scan.hpp"
#include "./sort_pairs.hpp"

using namespace vesin::cuda;

#include "kernels/sort_pairs.cuh"
const uint8_t CUDA_SORT_PAIRS_HEX[] = {
#include "generated/kernels/sort_pairs.cu.inc"
};
static const char* CUDA_SORT_PAIRS_CODE = reinterpret_cast<const char*>(CUDA_SORT_PAIRS_HEX);

#define VESIN_SORT_PAIRS_KERNEL(factory, name) \
    factory.create<decltype(name)>(#name, CUDA_SORT_PAIRS_CODE, "sort_pairs.cu", {"-std=c++17", "-default-device"})

SortBuffers::~SortBuffers() {
    try {
        GPULITE_CUDART_CALL(cudaFree(this->d_pairs_tmp));
        GPULITE_CUDART_CALL(cudaFree(this->d_shifts_tmp));
        GPULITE_CUDART_CALL(cudaFree(this->d_distances_tmp));
        GPULITE_CUDART_CALL(cudaFree(this->d_vectors_tmp));
    } catch (const std::runtime_error& e) {
        std::cerr << "Error freeing CUDA buffers: " << e.what() << std::endl;
    }
}

SortBuffers::SortBuffers(SortBuffers&& other) noexcept:
    SortBuffers() {
    *this = std::move(other);
}

SortBuffers& SortBuffers::operator=(SortBuffers&& other) noexcept {
    if (this != &other) {
        this->~SortBuffers();

        this->capacity = other.capacity;
        other.capacity = 0;

        this->d_pairs_tmp = other.d_pairs_tmp;
        other.d_pairs_tmp = nullptr;

        this->d_shifts_tmp = other.d_shifts_tmp;
        other.d_shifts_tmp = nullptr;

        this->d_distances_tmp = other.d_distances_tmp;
        other.d_distances_tmp = nullptr;

        this->d_vectors_tmp = other.d_vectors_tmp;
        other.d_vectors_tmp = nullptr;
    }
    return *this;
}

void SortBuffers::allocate(
    size_t n_pairs,
    bool return_shifts,
    bool return_distances,
    bool return_vectors,
    cudaStream_t stream
) {
    if (this->capacity < n_pairs) {
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_pairs_tmp, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_shifts_tmp, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_distances_tmp, stream));
        GPULITE_CUDART_CALL(cudaFreeAsync(this->d_vectors_tmp, stream));
        this->d_pairs_tmp = nullptr;
        this->d_shifts_tmp = nullptr;
        this->d_distances_tmp = nullptr;
        this->d_vectors_tmp = nullptr;
        this->capacity = 0;

        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_pairs_tmp, sizeof(size_t) * n_pairs * 2, stream));
        this->capacity = n_pairs;
    }

    // The optional buffers are allocated the first time they are asked for,
    // which can be a later call than the one that set the capacity, so they are
    // sized from the capacity rather than from this call's `n_pairs`.
    if (return_shifts && this->d_shifts_tmp == nullptr) {
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_shifts_tmp, sizeof(int32_t) * this->capacity * 3, stream));
    }

    if (return_distances && this->d_distances_tmp == nullptr) {
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_distances_tmp, sizeof(double) * this->capacity, stream));
    }

    if (return_vectors && this->d_vectors_tmp == nullptr) {
        GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_vectors_tmp, sizeof(double) * this->capacity * 3, stream));
    }
}

// Reorder the output pair list (and any optional aligned outputs) so that pairs
// come out sorted by the first particle index. Used by the bruteforce and
// Verlet paths — the cell-list path produces output already sorted.
void vesin::cuda::sort_pairs(
    size_t n_points,
    VesinOptions options,
    VesinNeighborList& neighbors
) {
    auto* extras = static_cast<CudaNeighborListExtras*>(neighbors.opaque);

    if (neighbors.length > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error(
            "too many pairs to sort on the GPU (the limit is 2^31); "
            "please open an issue on GitHub if you need more than that"
        );
    }

    auto& factory = gpulite::KernelFactory::instance(neighbors.device.device_id);

    auto& sort = extras->sort_buffers;
    sort.allocate(
        neighbors.length,
        options.return_shifts,
        options.return_distances,
        options.return_vectors,
        extras->stream
    );

    // Counting sort over the first index of each pair: how many pairs each
    // point owns, and where the pairs of each point start in the output.
    auto& counts = extras->pair_counts;
    counts.allocate(n_points, extras->stream);

    auto* copy_and_count_kernel = VESIN_SORT_PAIRS_KERNEL(factory, sort_pairs_copy_and_count);
    auto* scatter_kernel = VESIN_SORT_PAIRS_KERNEL(factory, sort_pairs_scatter);

    const size_t sort_threads = 256;
    auto config = gpulite::LaunchConfig();
    config.stream = extras->stream;
    config.gridDim = dim3((neighbors.length + sort_threads - 1) / sort_threads);
    config.blockDim = dim3(sort_threads);

    // The pass below accumulates into `d_counts` with atomics, so it has to
    // start from zero on every call.
    GPULITE_CUDART_CALL(cudaMemsetAsync(counts.d_counts, 0, sizeof(int32_t) * n_points, extras->stream));

    copy_and_count_kernel->launch(
        config,
        neighbors.pairs,
        neighbors.shifts,
        neighbors.distances,
        neighbors.vectors,
        sort.d_pairs_tmp,
        sort.d_shifts_tmp,
        sort.d_distances_tmp,
        sort.d_vectors_tmp,
        counts.d_counts,
        neighbors.length,
        options.return_shifts,
        options.return_distances,
        options.return_vectors
    );

    counts.scan(factory, extras->stream, n_points, counts.d_offsets);

    scatter_kernel->launch(
        config,
        sort.d_pairs_tmp,
        sort.d_shifts_tmp,
        sort.d_distances_tmp,
        sort.d_vectors_tmp,
        neighbors.pairs,
        neighbors.shifts,
        neighbors.distances,
        neighbors.vectors,
        counts.d_offsets,
        neighbors.length,
        options.return_shifts,
        options.return_distances,
        options.return_vectors
    );
}
