#ifndef VESIN_CUDA_SCAN_HPP
#define VESIN_CUDA_SCAN_HPP

#include <cstddef>
#include <cstdint>

#include <gpulite/gpulite.hpp>

namespace vesin::cuda {

struct PinnedReadback;

/// Counts on the device, and their exclusive prefix sum. This is used for the
/// number of points in each cell of the cell list, and for the number of pairs
/// of each point in all the algorithms writing their pairs in two passes: the
/// first pass counts the pairs of each point, `pairs_offsets` gives the offset
/// at which each point starts writing, and the second pass writes the pairs.
struct CountsPrefixSumCUDA {
    size_t capacity = 0;          // Capacity for the arrays below
    int32_t* d_counts = nullptr;  // [capacity] the counts
    int32_t* d_offsets = nullptr; // [capacity] exclusive prefix sum of d_counts

    // Scratch for the multi-block scan of d_counts, see `scan`
    int32_t* d_block_totals = nullptr;  // [ceil(capacity/1024)]
    int32_t* d_block_offsets = nullptr; // [ceil(capacity/1024)]
    int32_t* d_block_totals2 = nullptr; // [ceil(capacity/1024^2)]

    /// Make sure there is room for at least `n` elements in `counts` and
    /// `offsets`.
    void allocate(size_t n, cudaStream_t stream);

    /// Exclusive prefix sum of the first `n` entries of `d_counts`, written to
    /// `d_output`. This is usually `d_offsets`, unless the result needs to
    /// outlive these buffers.
    ///
    /// All the kernels are launched on `stream`, and this does not synchronize.
    void scan(gpulite::KernelFactory& factory, cudaStream_t stream, size_t n, int32_t* d_output) const;

    CountsPrefixSumCUDA() = default;
    ~CountsPrefixSumCUDA();

    CountsPrefixSumCUDA(CountsPrefixSumCUDA&& other) noexcept;
    CountsPrefixSumCUDA& operator=(CountsPrefixSumCUDA&& other) noexcept;

    CountsPrefixSumCUDA(const CountsPrefixSumCUDA&) = delete;
    CountsPrefixSumCUDA& operator=(const CountsPrefixSumCUDA&) = delete;
};

/// Exclusive prefix sum of the number of pairs of each point in
/// `counts.d_counts`, writing the offset at which each point should start
/// writing its pairs in `d_offsets`. `d_offsets` is usually `counts.d_offsets`,
/// unless the offsets need to outlive the calculation.
///
/// This returns the total number of pairs, and synchronizes the stream.
size_t pairs_offsets(
    gpulite::KernelFactory& factory,
    cudaStream_t stream,
    CountsPrefixSumCUDA& counts,
    PinnedReadback* pinned,
    size_t n_points,
    int32_t* d_offsets
);

} // namespace vesin::cuda


#endif // VESIN_CUDA_SCAN_HPP
