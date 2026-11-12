#include <cstddef>
#include <vector>

#include "./prefix_sum.hpp"
#include "./threadpool.hpp"

using namespace vesin::cpu;

void vesin::cpu::inclusive_prefix_sum(std::vector<size_t>& values, std::vector<size_t>& scratch, size_t n_threads) {
    auto n = values.size();
    // below this size, a single thread is faster than dispatching to the pool
    constexpr size_t MIN_PARALLEL_SCAN = 1 << 15;
    if (n_threads <= 1 || n < MIN_PARALLEL_SCAN) {
        for (size_t i = 1; i < n; i++) {
            values[i] += values[i - 1];
        }
        return;
    }

    // First compute the sum of each block, then the prefix sum of block sums,
    // and finally the prefix sum inside each block, starting from the sum of
    // all the blocks before.
    auto& pool = ThreadPool::global();
    auto n_blocks = n_threads;
    scratch.assign(n_blocks + 1, 0);

    pool.run(n_threads, n_blocks, Scheduling::dynamic(1), [&](size_t block, size_t) {
        auto begin = block * n / n_blocks;
        auto end = (block + 1) * n / n_blocks;
        size_t sum = 0;
        for (size_t i = begin; i < end; i++) {
            sum += values[i];
        }
        scratch[block + 1] = sum;
    });

    for (size_t block = 0; block < n_blocks; block++) {
        scratch[block + 1] += scratch[block];
    }

    pool.run(n_threads, n_blocks, Scheduling::dynamic(1), [&](size_t block, size_t) {
        auto begin = block * n / n_blocks;
        auto end = (block + 1) * n / n_blocks;
        auto running = scratch[block];
        for (size_t i = begin; i < end; i++) {
            running += values[i];
            values[i] = running;
        }
    });
}
