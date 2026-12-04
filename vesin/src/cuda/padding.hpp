#ifndef VESIN_CUDA_PADDING_HPP
#define VESIN_CUDA_PADDING_HPP

#include <cstddef>

#include "vesin.h"

namespace vesin::cuda {

/// Prepare `neighbors` for a calculation with `options.padded_to > 0` on one
/// of the paths writing pairs with atomics: allocate the output for exactly
/// `n_points * padded_to` pairs, and reset the per-point counters and the
/// overflow detection.
void prepare_padding(VesinNeighborList& neighbors, size_t n_points, VesinOptions options);

/// Finish a calculation with `options.padded_to > 0` started with
/// `prepare_padding`: fill the unused slots with padding pairs, set the length
/// of `neighbors`, and throw an error if any point had more than `padded_to`
/// neighbors.
void finish_padding(VesinNeighborList& neighbors, size_t n_points, VesinOptions options);

/// Reset the device-side record of points with too many neighbors to "no
/// point", before launching the kernels that update it with atomics.
void reset_padding_overflow(VesinNeighborList& neighbors);

/// Throw an error if any point had more than `padded_to` neighbors. This is
/// an `OutputTooSmall` error with pre-allocated outputs. This synchronizes the
/// stream. This is the same as calling `start_padding_overflow_check`,
/// synchronizing the stream, and calling `finish_padding_overflow_check`.
void check_padding_overflow(VesinNeighborList& neighbors, size_t n_points, VesinOptions options);

/// First half of `check_padding_overflow`: copy the device-side record of
/// points with too many neighbors to pinned memory, without synchronizing.
void start_padding_overflow_check(VesinNeighborList& neighbors);

/// Second half of `check_padding_overflow`: throw an error if any point had
/// more than `padded_to` neighbors, once the stream was synchronized after
/// `start_padding_overflow_check`.
void finish_padding_overflow_check(VesinNeighborList& neighbors, size_t n_points, VesinOptions options);

} // namespace vesin::cuda


#endif // VESIN_CUDA_PADDING_HPP
