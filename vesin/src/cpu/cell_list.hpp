#ifndef VESIN_CPU_CELL_LIST_HPP
#define VESIN_CPU_CELL_LIST_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "vesin.h"

#include "./types.hpp"

namespace vesin::cpu {

/// One contiguous range of sorted points visited by the neighbor search,
/// together with the periodic shift applied to all of them.
struct CellSegment {
    /// First sorted position in this segment
    size_t begin;
    /// One past the last sorted position in this segment
    size_t end;
    /// Cartesian shift to add to the positions of the points in this segment
    Vector shift;
    /// Integer shift (in units of the box vectors) corresponding to `shift`
    CellShift cell_shift;
    /// Is the cell containing the current point part of this segment, without
    /// any periodic shift? A full list must then skip the point itself, while a
    /// half list only takes the points after it.
    bool contains_self;
};

/// One row of the search stencil: all the cell offsets `(dx, dy, dz)` with
/// `dx_min <= dx <= dx_max`.
struct StencilRow {
    int32_t dy;
    int32_t dz;
    int32_t dx_min;
    int32_t dx_max;
};

/// Geometry of the cell grid and the corresponding search stencil, see
/// `CellList`.
struct CellGrid {
    /// number of cells in all directions
    std::array<size_t, 3> n_cells = {1, 1, 1};
    /// The search stencil, see the `CellList` documentation
    std::vector<StencilRow> rows;
};

/// All the parameters `CellGrid` depends on, used to re-use the grid of a
/// previous calculation when possible.
struct CellGridKey {
    Matrix matrix;
    std::array<bool, 3> periodic = {false, false, false};
    Vector distances_between_faces = {0, 0, 0};
    double cutoff = 0;
    size_t n_points = 0;
    bool full = false;

    bool operator==(const CellGridKey& other) const {
        return matrix == other.matrix && periodic == other.periodic &&
               distances_between_faces == other.distances_between_faces &&
               cutoff == other.cutoff && n_points == other.n_points &&
               full == other.full;
    }
};

/// All memory allocations used by the CPU cell-list algorithm, stored
/// separately from `CellList` so they can be reused across calls to
/// `cell_list_neighbors()`. Each call clears and rewrites the data, only the
/// allocations (vector capacity) are kept.
struct CellListBuffersCPU {
    /// Grid used by the last calculation, and the parameters it was created
    /// with. This is re-used as long as the parameters stay the same, since
    /// picking the grid and building the stencil is not free. `grid_key` is
    /// empty until the first grid is created.
    CellGrid grid;
    std::optional<CellGridKey> grid_key;

    /// `point_cell[i]` is the linear index of the cell containing point `i`
    std::vector<uint32_t> point_cell;
    /// `point_shift[i]` is the periodic shift wrapping point `i` into the box
    std::vector<CellShift> point_shift;

    /// `cell_start[c]` is the first sorted position in cell `c`, and
    /// `cell_start[n_cells]` is the total number of points.
    std::vector<size_t> cell_start;

    /// `original_index[s]` is the original point index at sorted position `s`.
    std::vector<size_t> original_index;
    /// `sorted_shifts[s]` is the CellShift of the point at sorted position `s`.
    std::vector<CellShift> sorted_shifts;
    /// Positions of the points at sorted position `s`, wrapped back into the
    /// unit cell, stored one component at the time so the distance loops can
    /// be vectorized.
    std::vector<double> sorted_x;
    std::vector<double> sorted_y;
    std::vector<double> sorted_z;

    /// `pair_offsets[i]` is the number of pairs with point `i` as their first
    /// point, then (after a prefix sum) where these pairs start in the output.
    std::vector<size_t> pair_offsets;

    /// Per-task partial sums for the parallel prefix sums
    std::vector<size_t> partial_sums;

    /// Per-thread scratch space for `CellList::cell_segments()`
    std::vector<std::vector<CellSegment>> segments;
};

/// Cost of checking one candidate pair in the cell list search, in
/// microseconds. This is measured on a small synthetic system the first time
/// it is needed.
double candidate_cost_us();

/// Cost of writing out one pair, in units of `candidate_cost_us()`
constexpr double PAIR_COST = 6.0;

/// Cost of filtering one candidate pair of the Verlet list, in units of
/// `candidate_cost_us()`
constexpr double FILTER_CANDIDATE_COST = 3.0;

void cell_list_neighbors(
    const Vector* points,
    size_t n_points,
    BoundingBox box,
    VesinOptions options,
    CellListBuffersCPU& buffers,
    VesinNeighborList& neighbors,
    size_t& capacity
);

/// The cell list is used to sort points inside bins/cells.
///
/// Points are binned into a 3-D grid of cells whose size is determined by the
/// cutoff and the bounding box. `build()` sorts all points by cell, and the
/// neighbor search then walks the cells around each cell.
///
/// The data arrays live in a caller-owned `CellListBuffersCPU`, so the
/// allocated storage can be reused across neighbor list calls; this `CellList`
/// only holds the grid geometry (box, cells per direction, search stencil) and
/// a reference to the buffers.
///
/// ## Sorted layout
///
/// `build()` assigns each point to a cell (computing the periodic wrap shift if
/// the box is periodic), then lays out all the points cell by cell, in
/// row-major cell order (x varies fastest). Within a cell, points are kept in
/// their original order, which makes the output deterministic. Arrays indexed
/// by the "sorted position" `s` store the point data: the original index, the
/// periodic wrap shift and the wrapped position. `cell_start[c]` gives the
/// first sorted position of cell `c`, and cell `c` contains the points in
/// `[cell_start[c], cell_start[c + 1])`.
///
/// ## Search stencil
///
/// The search stencil is the set of cell offsets `(dx, dy, dz)` to visit
/// around a cell to find all the neighbors of the points in this cell. The
/// same stencil is used for all cells.
///
/// Since x varies fastest, a run of consecutive cells along x is also a
/// contiguous range of sorted positions. The search stencil is stored as a
/// list of rows, each one covering a range of offsets along x for a given
/// offset along y and z. Visiting a row around a given cell is then a scan over
/// one contiguous range of points (or a few ranges, when the row wraps around
/// the periodic boundaries), see `cell_segments()`.
///
/// ## Example
///
/// Take a periodic 6 x 4 grid (looking at a single `z` slice, `dz = 0`), with
/// a stencil going from `dx = -2` to `dx = +2` and from `dy = -1` to `dy = +1`.
/// The linear index of cell `(x, y)` is `x + 6 * y`. Here is the full-list
/// stencil around the cell `@@` at `(4, 1)`, i.e. cell 10:
///
/// ```text
///          x =  0   1   2   3   4   5
///   y = 0     [++][  ][##][##][##][##]   <- row (dy = -1, dx in [-2, 2])
///   y = 1     [++][  ][##][##][@@][##]   <- row (dy =  0, dx in [-2, 2])
///   y = 2     [++][  ][##][##][##][##]   <- row (dy = +1, dx in [-2, 2])
///   y = 3     [  ][  ][  ][  ][  ][  ]      (out of the stencil)
/// ```
///
/// Each row covers `x = 2 ... 6` around this cell, and `x = 6` wraps around the
/// periodic boundary to `x = 0` (`++`). The rows are then split in two segments
/// each: one for `x = 2 ... 5` without shift, and one for `x = 0` with a shift
/// of `+1` along the first box vector.
///
/// In memory, row `y = 1` is cells 6 to 11, and the corresponding points are
/// contiguous in the sorted arrays:
///
/// ```text
///   cell          6         7         8         9        10        11
///            |  x = 0  |  x = 1  |  x = 2  |  x = 3  |  x = 4  |  x = 5  |
///            ^         ^         ^                                       ^
///    cell_start[6]     |   cell_start[8]                      cell_start[12]
///              cell_start[7]
///
///            [segment B]         [              segment A                ]
///            shift: +1 along     no shift, contains the current point
///            first box vector
/// ```
///
/// Segment A contains the cell of the current point itself, so a full list
/// scans `[begin, sorted_i)` and `(sorted_i, end)` to skip the point itself,
/// and a half list only scans `(sorted_i, end)`.
///
/// A half list only keeps one of `{offset, -offset}`: here, that would be the
/// row `dy = +1` entirely and `dx = 0 ... 2` in the row `dy = 0`, and not the
/// row `dy = -1`.
///
/// The segments only depend on the cell, so they are computed once per cell
/// and then re-used for all the points in this cell. In 3D, the stencil also
/// contains rows for all the `dz` offsets, and rows can be shorter than the
/// full `[-n_search, n_search]` range when the cells at their ends are too far
/// away to contain any neighbor.
class CellList {
public:
    /// Create a new `CellList` for the given bounding box and cutoff,
    /// determining all required parameters. `n_points` is the number of points
    /// that will be given to `build()`, and `full` selects whether the stencil
    /// is set up for a full or a half neighbor list. All data arrays are stored
    /// in `buffers`, which must outlive this object.
    CellList(CellListBuffersCPU& buffers, BoundingBox box, double cutoff, size_t n_points, bool full);

    /// Sort the points into cells, using up to `n_threads` threads from the
    /// global thread pool.
    void build(const Vector* points, size_t n_points, size_t n_threads);

    /// Total number of cells in the grid
    size_t n_cells_total() const {
        const auto& n_cells = buffers_.grid.n_cells;
        return n_cells[0] * n_cells[1] * n_cells[2];
    }

    /// Number of cells in each direction of the grid.
    const std::array<size_t, 3>& n_cells() const {
        return buffers_.grid.n_cells;
    }

    /// Number of rows in the search stencil
    size_t stencil_rows() const {
        return buffers_.grid.rows.size();
    }

    /// Estimated cost of the search around a single point, in units of the
    /// cost of checking one candidate pair.
    double search_cost(size_t n_points) const;

    /// Estimated cost of setting up the segments around a single cell, in
    /// units of the cost of checking one candidate pair.
    double segments_setup_cost() const;

    /// Get the bounding box.
    const BoundingBox& box() const {
        return box_;
    }

    /// Compute all the segments of points to visit to find the neighbors of
    /// the points in `cell`, storing them in `segments`
    void cell_segments(size_t cell, std::vector<CellSegment>& segments) const;

    /// Largest absolute value (in each direction) of the periodic shift
    /// `CellSegment::cell_shift` of the segments created by `cell_segments()`,
    /// over all cells.
    std::array<int32_t, 3> max_segment_shift() const;

private:
    /// Compute the linear index of the cell containing a point at `position`,
    /// together with the periodic wrap shift used to place it inside the cell.
    std::pair<size_t, CellShift> point_cell(Vector position) const;

    /// Data arrays for the cell list, owned by the caller. This also
    /// contains the grid (`buffers_.grid`).
    CellListBuffersCPU& buffers_;

    BoundingBox box_;
};

/// Write a padding pseudo-pair `(point, SIZE_MAX)` with zero shift, distance
/// and vector at `index` in `neighbors`, used for `options.padded_to`.
inline void set_padding_pair(VesinNeighborList& neighbors, size_t index, size_t point, const VesinOptions& options) {
    neighbors.pairs[index][0] = point;
    neighbors.pairs[index][1] = std::numeric_limits<size_t>::max();
    if (options.return_shifts) {
        neighbors.shifts[index][0] = 0;
        neighbors.shifts[index][1] = 0;
        neighbors.shifts[index][2] = 0;
    }
    if (options.return_distances) {
        neighbors.distances[index] = 0.0;
    }
    if (options.return_vectors) {
        neighbors.vectors[index][0] = 0.0;
        neighbors.vectors[index][1] = 0.0;
        neighbors.vectors[index][2] = 0.0;
    }
}

/// Wrapper around `VesinNeighborList` that manages the output buffers,
/// keeping them allocated to at least `capacity` entries across calls.
class GrowableNeighborList {
public:
    VesinNeighborList& neighbors;
    size_t capacity;
    VesinOptions options;

    size_t length() const {
        return neighbors.length;
    }

    // reset length to 0, and allocate/deallocate members of
    // `neighbors` according to `options`
    void reset();

    // grow the output buffers to hold at least `new_size` entries & update
    // capacity. This is a no-op if `new_size <= capacity`. This function does
    // not update the `length` of `neighbors`.
    void grow(size_t new_size);
};

} // namespace vesin::cpu


#endif
