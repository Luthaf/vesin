#ifndef VESIN_CUDA_SORT_PAIRS_HPP
#define VESIN_CUDA_SORT_PAIRS_HPP

#include <cstddef>
#include <cstdint>

#include <gpulite/gpulite.hpp>

#include "vesin.h"

namespace vesin::cuda {

struct SortBuffers {
    size_t capacity = 0;                  // Capacity for the pair buffers below (number of pairs)
    size_t (*d_pairs_tmp)[2] = nullptr;   // [capacity] temporary pair indices for sorting
    int32_t (*d_shifts_tmp)[3] = nullptr; // [capacity] temporary shifts for sorting
    double* d_distances_tmp = nullptr;    // [capacity] temporary distances for sorting
    double (*d_vectors_tmp)[3] = nullptr; // [capacity * 3] temporary vectors for sorting

    void allocate(
        size_t n_pairs,
        bool return_shifts,
        bool return_distances,
        bool return_vectors,
        cudaStream_t stream
    );

    SortBuffers() = default;
    ~SortBuffers();

    SortBuffers(SortBuffers&& other) noexcept;
    SortBuffers& operator=(SortBuffers&& other) noexcept;

    SortBuffers(const SortBuffers&) = delete;
    SortBuffers& operator=(const SortBuffers&) = delete;
};

/// Sort the pairs in `neighbors` by the first particle index, using a counting
/// sort on the GPU over the `n_points` possible values of that index.
void sort_pairs(size_t n_points, VesinOptions options, VesinNeighborList& neighbors);

} // namespace vesin::cuda


#endif // VESIN_CUDA_SORT_PAIRS_HPP
