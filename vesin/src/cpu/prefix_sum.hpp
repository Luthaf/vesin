#ifndef VESIN_CPU_PREFIX_SUM_HPP
#define VESIN_CPU_PREFIX_SUM_HPP

#include <cstddef>
#include <vector>

namespace vesin::cpu {

/// In-place inclusive prefix sum of `values`, using up to `n_threads` threads
/// from the global thread pool for large arrays. `scratch` is used as
/// temporary storage.
void inclusive_prefix_sum(std::vector<size_t>& values, std::vector<size_t>& scratch, size_t n_threads);

} // namespace vesin::cpu


#endif
