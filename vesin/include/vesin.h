#ifndef VESIN_H
#define VESIN_H

#include <stddef.h>
#include <stdint.h>

// clang-format off
#if defined(VESIN_SHARED)
    #if defined(VESIN_EXPORTS)
        #if defined(__clang__) || defined(__GNUC__) || defined(__GNUG__)
            #define VESIN_API __attribute__((visibility("default")))
        #elif defined(_MSC_VER)
            #define VESIN_API __declspec(dllexport)
        #else
            #define VESIN_API
        #endif
    #else
        #if defined(__clang__) || defined(__GNUC__) || defined(__GNUG__)
            #define VESIN_API __attribute__((visibility("default")))
        #elif defined(_MSC_VER)
            #define VESIN_API __declspec(dllimport)
        #else
            #define VESIN_API
        #endif
    #endif
#else
    #define VESIN_API
#endif
// clang-format on

#ifdef __cplusplus
extern "C" {
#endif

/// The calculation succeeded
#define VESIN_SUCCESS 0
/// The calculation failed, the error message contains more information
#define VESIN_FAILURE 1
/// The calculation failed because the output arrays pre-allocated by the
/// caller are too small (see `VesinOptions::pre_allocated_outputs`). The
/// `length` of the `VesinNeighborList` is set to the number of pairs the arrays
/// should be able to hold for the calculation to succeed.
#define VESIN_OUTPUT_TOO_SMALL 2

/// Algorithm to use for neighbor list construction
enum VesinAlgorithm {
    /// Automatically select algorithm based on system characteristics (number
    /// of points, size of the box, …), this is the default and recommended
    /// option.
    VesinAutoAlgorithm = 0,
    /// Brute-force O(n^2) algorithm, this requires minimum image convention in
    /// CUDA, and is not available on CPU.
    VesinBruteForce = 1,
    /// Cell list algorithm with O(n) scaling
    VesinCellList = 2,
};

/// Options for a neighbor list calculation
struct VesinOptions {
    /// Spherical cutoff, only pairs below this cutoff will be included
    double cutoff;
    /// Should the returned neighbor list be a full list (include both `i -> j`
    /// and `j -> i` pairs) or a half list (include only `i -> j`)?
    bool full;
    /// Should the neighbor list be sorted? If `true`, the returned pairs will
    /// be sorted by the first point index (`i`). The order of the second point
    /// index (`j`) and shifts in the list of pairs is unspecified.
    bool sorted;
    /// Number of outgoing pairs to pad each point to in full lists.
    ///
    /// If this is set to zero (default), no padding is applied.
    ///
    /// If this is non-zero, `full` must be `true`. The neighbor list will
    /// contain exactly `n_points * padded_to` pairs. Missing pairs are padded
    /// with pseudo-pairs `(i, SIZE_MAX)` with zero shifts/distances/vectors. If
    /// any point has more neighbors than `padded_to`, the calculation will
    /// fail.
    size_t padded_to;
    /// Which algorithm to use for the calculation
    VesinAlgorithm algorithm;
    /// Skin size for Verlet caching. A positive value enables caching: vesin
    /// builds the cached topology with `cutoff + skin` and reuses it until an
    /// atom moves more than `skin / 2` from the cached reference positions. A
    /// negative value sets the skin to an unspecified fraction of the cutoff
    /// that is optimal for the current implementation. A value of zero disables
    /// caching.
    double skin;
    /// Number of CPU threads to use. This must be zero or positive. A value of
    /// zero means using the `OMP_NUM_THREADS` environment variable when set to a
    /// positive value, or otherwise defaulting to the number of available CPU
    /// cores.
    int32_t n_threads;

    /// Should the returned `VesinNeighborList` contain `shifts`?
    bool return_shifts;
    /// Should the returned `VesinNeighborList` contain `distances`?
    bool return_distances;
    /// Should the returned `VesinNeighborList` contain `vector`?
    bool return_vectors;

    /// Should vesin write the output in arrays pre-allocated by the caller?
    ///
    /// If this is `true`, all the arrays requested by the options above
    /// (`pairs`, and `shifts`, `distances` or `vectors`) must be set in
    /// `VesinNeighborList` before the call, and its `length` must be set to the
    /// number of pairs these arrays can hold. vesin writes the pairs directly
    /// in these arrays. These arrays stay owned by the caller, and are never
    /// released by vesin.
    ///
    /// If the arrays are too small (including when a point has more neighbors
    /// than `padded_to`), `vesin_neighbors` returns `VESIN_OUTPUT_TOO_SMALL`
    /// and sets `VesinNeighborList::length` to the number of pairs needed. The
    /// content of the arrays is then unspecified.
    ///
    /// If this is `false` (the default), vesin allocates the output arrays
    /// itself, and re-uses them across calls. The pointers to these arrays must
    /// not be modified by the caller.
    bool pre_allocated_outputs;
};

/// Device on which the data can be
enum VesinDeviceKind {
    /// Unknown device, used for default initialization and to indicate no
    /// allocated data.
    VesinUnknownDevice = 0,
    /// CPU device
    VesinCPU = 1,
    /// CUDA device
    VesinCUDA = 2,
};

/// Represents a device on which data can be allocated.
///
/// This structure combines the device type (CPU or CUDA) with an optional
/// device index. For CPU allocations, `device_id` is always 0. For CUDA
/// allocations, `device_id` specifies which GPU to use (e.g., 0, 1, 2).
///
/// Example usage:
/// ```c
/// VesinDevice cpu { VesinCPU, 0 };
/// VesinDevice gpu0 { VesinCUDA, 0 };
/// VesinDevice gpu1 { VesinCUDA, 1 };
/// ```
struct VesinDevice {
    /// Type of the device
    VesinDeviceKind type;
    /// Device index (0 for CPU, GPU index for CUDA)
    int32_t device_id = 0;
};

/// The actual neighbor list
///
/// This is organized as a list of pairs, where each pair can contain the
/// following data:
///
/// - indices of the points in the pair;
/// - distance between points in the pair, accounting for periodic boundary
///   conditions;
/// - vector between points in the pair, accounting for periodic boundary
///   conditions;
/// - periodic shift that created the pair. This is only relevant when using
///   periodic boundary conditions, and contains the number of bounding box we
///   need to cross to create the pair. If the positions of the points are `r_i`
///   and `r_j`, the bounding box is described by a matrix of three vectors `H`,
///   and the periodic shift is `S`, the distance vector for a given pair will
///   be given by `r_ij = r_j - r_i + S @ H`.
///
/// Under periodic boundary conditions, two atoms can be part of multiple pairs,
/// each pair having a different periodic shift.
struct VESIN_API VesinNeighborList {
#ifdef __cplusplus
    VesinNeighborList():
        length(0),
        device({VesinUnknownDevice, 0}),
        pairs(nullptr),
        shifts(nullptr),
        distances(nullptr),
        vectors(nullptr) {}
#endif

    /// Number of pairs in this neighbor list.
    ///
    /// When using `VesinOptions::pre_allocated_outputs`, this must be set
    /// before each call to the number of pairs the pre-allocated arrays can
    /// hold.
    ///
    /// If the call returns `VESIN_OUTPUT_TOO_SMALL`, this contains the number
    /// of pairs the arrays must be able to hold for a calculation to succeed.
    size_t length;
    /// Device used for the data allocations
    VesinDevice device;
    /// Array of pairs (storing the indices of the first and second point in the
    /// pair), containing `length` elements.
    size_t (*pairs)[2];
    /// Array of box shifts, one for each `pair`. This is only set if
    /// `options.return_shifts` was `true` during the calculation.
    int32_t (*shifts)[3];
    /// Array of pair distance (i.e. distance between the two points), one for
    /// each pair. This is only set if `options.return_distances` was `true`
    /// during the calculation.
    double* distances;
    /// Array of pair vector (i.e. vector between the two points), one for
    /// each pair. This is only set if `options.return_vectors` was `true`
    /// during the calculation.
    double (*vectors)[3];

    /// Private pointer used to hold additional internal data
    void* opaque = nullptr;

    // TODO: custom memory allocators?
};

/// Free all allocated memory inside a `VesinNeighborList`, according to its
/// `device`.
void VESIN_API vesin_free(struct VesinNeighborList* neighbors);

/// Compute a neighbor list.
///
/// The data is returned in a `VesinNeighborList`. For an initial call, the
/// `VesinNeighborList` should be zero-initialized (or default-initalized in
/// C++). The `VesinNeighborList` can be re-used across calls to this functions
/// to re-use memory allocations, and once it is no longer needed, users should
/// call `vesin_free` to release the corresponding memory.
///
/// `stream` is the CUDA stream on which to run the calculation. It must be set
/// to `NULL` for CPU devices. For CUDA devices, `NULL` is the same as
/// `cudaStreamLegacy`. All the device work (kernel launches, memory copies, …)
/// happens in order on this stream: the inputs only need to be ready on this
/// stream when calling this function, and the outputs are ready on this stream
/// when it returns. This function might still synchronize and block on this
/// stream at some point during the calculation.
///
/// @param points positions of all points in the system;
/// @param n_points number of elements in the `points` array
/// @param box bounding box for the system. If the system is non-periodic,
///     this is ignored. This should contain the three vectors of the bounding
///     box, one vector per row of the matrix.
/// @param periodic is the system using periodic boundary conditions? This
///     should be an array of three booleans, one for each dimension.
/// @param device device where the `points` and `box` data is allocated.
/// @param stream stream on which to run the calculation
/// @param options options for the calculation
/// @param neighbors non-NULL pointer to `VesinNeighborList` that will be used
///     to store the computed list of neighbors.
/// @param error_message Pointer to a `char*` that wil be set to the error
///     message if this function fails. This does not need to be freed when no
///     longer needed.
/// @returns `VESIN_SUCCESS` if the calculation succeeded, `VESIN_OUTPUT_TOO_SMALL`
///     if the arrays pre-allocated by the caller are too small (see
///     `VesinOptions::pre_allocated_outputs`), and `VESIN_FAILURE` for all
///     other errors.
int32_t VESIN_API vesin_neighbors(
    const double (*points)[3],
    size_t n_points,
    const double box[3][3],
    const bool periodic[3],
    VesinDevice device,
    void* stream,
    struct VesinOptions options,
    struct VesinNeighborList* neighbors,
    const char** error_message
);

#ifdef __cplusplus

} // extern "C"

#endif

#endif
