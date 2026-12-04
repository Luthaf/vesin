#include <cassert>
#include <cstdint>
#include <iostream>

#include <stdexcept>
#include <string>

#include <gpulite/gpulite.hpp>

#include "./extra_data.hpp"
#include "./scan.hpp"

#include "kernels/scan.cuh"

using namespace vesin::cuda;

const uint8_t CUDA_SCAN_HEX[] = {
#include "generated/kernels/scan.cu.inc"
};
static const char* CUDA_SCAN_CODE = reinterpret_cast<const char*>(CUDA_SCAN_HEX);

#define VESIN_SCAN_KERNEL(factory, name) \
    factory.create<decltype(name)>(#name, CUDA_SCAN_CODE, "scan.cu", {"-std=c++17", "-default-device"})

CountsPrefixSumCUDA::~CountsPrefixSumCUDA() {
    try {
        GPULITE_CUDART_CALL(cudaFree(this->d_counts));
        GPULITE_CUDART_CALL(cudaFree(this->d_offsets));
        GPULITE_CUDART_CALL(cudaFree(this->d_block_totals));
        GPULITE_CUDART_CALL(cudaFree(this->d_block_offsets));
        GPULITE_CUDART_CALL(cudaFree(this->d_block_totals2));
    } catch (const std::runtime_error& e) {
        std::cerr << "Error freeing CUDA buffers: " << e.what() << std::endl;
    }
}

CountsPrefixSumCUDA::CountsPrefixSumCUDA(CountsPrefixSumCUDA&& other) noexcept:
    CountsPrefixSumCUDA() {
    *this = std::move(other);
}

CountsPrefixSumCUDA& CountsPrefixSumCUDA::operator=(CountsPrefixSumCUDA&& other) noexcept {
    if (this != &other) {
        this->~CountsPrefixSumCUDA();

        this->capacity = other.capacity;
        other.capacity = 0;

        this->d_counts = other.d_counts;
        other.d_counts = nullptr;

        this->d_offsets = other.d_offsets;
        other.d_offsets = nullptr;

        this->d_block_totals = other.d_block_totals;
        other.d_block_totals = nullptr;

        this->d_block_offsets = other.d_block_offsets;
        other.d_block_offsets = nullptr;

        this->d_block_totals2 = other.d_block_totals2;
        other.d_block_totals2 = nullptr;
    }
    return *this;
}

void CountsPrefixSumCUDA::allocate(size_t n, cudaStream_t stream) {
    if (this->capacity >= n) {
        return;
    }

    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_counts, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_offsets, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_block_totals, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_block_offsets, stream));
    GPULITE_CUDART_CALL(cudaFreeAsync(this->d_block_totals2, stream));
    this->d_counts = nullptr;
    this->d_offsets = nullptr;
    this->d_block_totals = nullptr;
    this->d_block_offsets = nullptr;
    this->d_block_totals2 = nullptr;
    this->capacity = 0;

    size_t n_blocks = (n + VESIN_SCAN_ELEMENTS_PER_BLOCK - 1) / VESIN_SCAN_ELEMENTS_PER_BLOCK;
    size_t n_blocks_2 = (n_blocks + VESIN_SCAN_ELEMENTS_PER_BLOCK - 1) / VESIN_SCAN_ELEMENTS_PER_BLOCK;

    GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_counts, sizeof(int32_t) * n, stream));
    GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_offsets, sizeof(int32_t) * n, stream));
    GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_block_totals, sizeof(int32_t) * n_blocks, stream));
    GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_block_offsets, sizeof(int32_t) * n_blocks, stream));
    GPULITE_CUDART_CALL(cudaMallocAsync((void**)&this->d_block_totals2, sizeof(int32_t) * n_blocks_2, stream));

    this->capacity = n;
}

void CountsPrefixSumCUDA::scan(
    gpulite::KernelFactory& factory,
    cudaStream_t stream,
    size_t n,
    int32_t* d_output,
    int32_t* total
) const {
    assert(n <= this->capacity);

    size_t n_scan_blocks = (n + VESIN_SCAN_ELEMENTS_PER_BLOCK - 1) / VESIN_SCAN_ELEMENTS_PER_BLOCK;
    size_t n_scan_blocks_2 = (n_scan_blocks + VESIN_SCAN_ELEMENTS_PER_BLOCK - 1) / VESIN_SCAN_ELEMENTS_PER_BLOCK;

    if (n_scan_blocks_2 > VESIN_SCAN_MAX_BLOCKS) {
        throw std::runtime_error(
            "too many elements (" + std::to_string(n) + ") for the two-level "
            "device prefix scan (the limit is ~68 billion). This should not happen."
        );
    }

    auto* scan_phase_1 = VESIN_SCAN_KERNEL(factory, exclusive_scan_phase_1);
    auto* scan_phase_2 = VESIN_SCAN_KERNEL(factory, exclusive_scan_phase_2);
    auto* scan_phase_3 = VESIN_SCAN_KERNEL(factory, exclusive_scan_phase_3);

    auto config = gpulite::LaunchConfig();
    config.blockDim = dim3(VESIN_SCAN_THREADS);
    config.stream = stream;

    // Each block of 256 threads processes 1024 elements (4 per thread):
    //   - Each thread loads and sums its 4 elements
    //   - Hillis-Steele inclusive scan over the 256 per-thread sums (shared mem)
    //   - Each thread writes the exclusive scan of its 4 elements to d_output
    //   - The last thread stores the block's total to d_block_totals[blockIdx.x]
    //
    // After this, d_output holds the correct exclusive scan *within* each block,
    // but blocks don't know their offset relative to earlier blocks.
    // d_block_totals[i] = total count of elements in blocks 0..i.
    config.gridDim = dim3(n_scan_blocks);
    scan_phase_1->launch(config, this->d_counts, d_output, this->d_block_totals, n, total);

    if (n_scan_blocks == 1) {
        // A single block covers the whole input, so the local scan phase 1 just
        // wrote is already the global one: phase 2 would only set the single
        // block total to zero, and phase 3 would add that zero back. Skipping
        // both saves two kernel launches, which is worth having for the small
        // systems where the launch latency is the whole cost of the call.
        return;
    }

    if (n_scan_blocks <= VESIN_SCAN_MAX_BLOCKS) {
        config.gridDim = dim3(1);
        scan_phase_2->launch(config, this->d_block_totals, n_scan_blocks, total);

        config.gridDim = dim3(n_scan_blocks);
        scan_phase_3->launch(config, d_output, this->d_block_totals, n);
    } else {
        // The level-1 block totals array has more than 256 elements, so it
        // can't be scanned by a single phase-2 block. We apply the same 3-phase
        // scan to d_block_totals itself, producing per-block offsets that are
        // then added back at both levels.
        //
        // Level 2 phase 1: scan d_block_totals → d_block_offsets (local scan
        //   within each level-2 block), collect level-2 block totals in
        //   d_block_totals2. d_block_offsets now holds correct values within
        //   each level-2 block, but not globally.
        //
        // Level 2 phase 2: exclusive scan of d_block_totals2 in a single block
        //   (≤256 elements by construction). After this, d_block_totals2[i] =
        //   the offset to add to level-2 block i's results.
        //
        // Level 2 phase 3: add level-2 offsets to d_block_offsets. After this,
        //   d_block_offsets holds the correct global exclusive prefix sum of
        //   the level-1 block totals — i.e. d_block_offsets[i] = the global
        //   offset for level-1 block i.
        //
        // Level 1 phase 3: add d_block_offsets[blockIdx.x] to every element in
        //   d_output. After this, d_output holds the correct global exclusive
        //   prefix sum of d_counts.

        // Level 2 phase 1
        config.gridDim = dim3(n_scan_blocks_2);
        int32_t* no_total = nullptr;
        scan_phase_1->launch(config, this->d_block_totals, this->d_block_offsets, this->d_block_totals2, n_scan_blocks, no_total);

        // Level 2 phase 2
        config.gridDim = dim3(1);
        scan_phase_2->launch(config, this->d_block_totals2, n_scan_blocks_2, total);

        // Level 2 phase 3: add level-2 offsets to level-1 block offsets
        config.gridDim = dim3(n_scan_blocks_2);
        scan_phase_3->launch(config, this->d_block_offsets, this->d_block_totals2, n_scan_blocks);

        // Level 1 phase 3: add level-1 block offsets to per-element scan
        config.gridDim = dim3(n_scan_blocks);
        scan_phase_3->launch(config, d_output, this->d_block_offsets, n);
    }
}

void vesin::cuda::start_pairs_offsets(
    gpulite::KernelFactory& factory,
    CudaNeighborListExtras* extras,
    CountsPrefixSumCUDA& counts,
    size_t n_points,
    int32_t* d_offsets
) {
    // the scan writes the total directly to pinned memory
    counts.scan(factory, extras->stream, n_points, d_offsets, &extras->pinned->n_pairs);
}

size_t vesin::cuda::finish_pairs_offsets(const CudaNeighborListExtras* extras) {
    // the scan uses 32-bit integers, so a negative total means it overflowed
    auto total = extras->pinned->n_pairs;
    if (total < 0) {
        throw std::runtime_error(
            "too many pairs for the CUDA neighbor list (the limit is 2^31); "
            "please open an issue on GitHub if you need more than that"
        );
    }

    return static_cast<size_t>(total);
}

size_t vesin::cuda::pairs_offsets(
    gpulite::KernelFactory& factory,
    CudaNeighborListExtras* extras,
    CountsPrefixSumCUDA& counts,
    size_t n_points,
    int32_t* d_offsets
) {
    start_pairs_offsets(factory, extras, counts, n_points, d_offsets);
    GPULITE_CUDART_CALL(cudaStreamSynchronize(extras->stream));
    return finish_pairs_offsets(extras);
}
