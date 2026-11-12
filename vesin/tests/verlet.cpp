#include <cstdlib>

#include <catch2/catch_test_macros.hpp>

#include "../src/cpu/cell_list.hpp"
#include "../src/cpu/verlet.hpp"

TEST_CASE("Verlet filter keeps allocation capacity for smaller output") {
    auto options = VesinOptions();
    options.cutoff = 1.0;
    options.skin = 0.6;
    options.full = false;
    options.sorted = false;
    options.algorithm = VesinCellList;
    options.return_shifts = true;
    options.return_distances = false;
    options.return_vectors = false;

    vesin::cpu::Matrix box_matrix;
    bool periodic[3] = {false, false, false};

    vesin::cpu::Vector lot_of_pairs_points[] = {
        {0.0, 0.0, 0.0},
        {0.9, 0.0, 0.0},
        {1.8, 0.0, 0.0},
        {2.7, 0.0, 0.0},
    };
    vesin::cpu::Vector few_pairs_points[] = {
        {0.0, 0.0, 0.0},
        {1.19, 0.0, 0.0},
        {1.51, 0.0, 0.0},
        {2.7, 0.0, 0.0},
    };

    auto verlet_buffers = vesin::cpu::VerletBuffersCPU();
    auto verlet = vesin::cpu::VerletList(verlet_buffers);
    verlet.set_options(options);
    size_t output_capacity = 0;

    auto lot_of_pairs_box = vesin::cpu::BoundingBox(box_matrix, periodic);
    lot_of_pairs_box.make_bounding_for(lot_of_pairs_points, 4, options.cutoff);
    auto cell_list_buffers = vesin::cpu::CellListBuffersCPU();
    REQUIRE(verlet.rebuild(lot_of_pairs_points, 4, lot_of_pairs_box, cell_list_buffers));

    auto few_pairs_box = vesin::cpu::BoundingBox(box_matrix, periodic);
    few_pairs_box.make_bounding_for(few_pairs_points, 4, options.cutoff);
    REQUIRE_FALSE(verlet.needs_rebuild(few_pairs_points, 4, few_pairs_box));

    auto neighbors = VesinNeighborList();
    neighbors.device = {VesinCPU, 0};
    verlet.filter(lot_of_pairs_points, lot_of_pairs_box, options, neighbors, output_capacity);
    REQUIRE(neighbors.length == 3);
    REQUIRE(output_capacity >= 3);

    auto initial_capacity = output_capacity;

    verlet.filter(few_pairs_points, few_pairs_box, options, neighbors, output_capacity);
    REQUIRE(neighbors.length == 1);
    CHECK(output_capacity == initial_capacity);

    verlet.filter(lot_of_pairs_points, lot_of_pairs_box, options, neighbors, output_capacity);
    REQUIRE(neighbors.length == 3);
    CHECK(output_capacity == initial_capacity);

    // this list was filled directly, not through `vesin_neighbors`
    std::free(neighbors.pairs);
    std::free(neighbors.shifts);
    std::free(neighbors.distances);
    std::free(neighbors.vectors);
}

TEST_CASE("Periodic systems use minimum-image distance for rebuild") {
    auto options = VesinOptions();
    options.cutoff = 0.25;
    options.skin = 0.2;
    options.full = false;
    options.sorted = false;
    options.algorithm = VesinCellList;
    options.return_shifts = true;
    options.return_distances = false;
    options.return_vectors = false;

    auto box_matrix = vesin::cpu::Matrix({{
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }});
    bool periodic[3] = {true, true, true};

    vesin::cpu::Vector initial_points[] = {
        {0.12, 0.11, 0.31},
        {0.95, 0.11, 0.31},
    };
    auto ref_box = vesin::cpu::BoundingBox(box_matrix, periodic);
    ref_box.make_bounding_for(initial_points, 2, options.cutoff);

    auto verlet_buffers = vesin::cpu::VerletBuffersCPU();
    auto state = vesin::cpu::VerletList(verlet_buffers);
    state.set_options(options);
    auto cell_list_buffers = vesin::cpu::CellListBuffersCPU();
    REQUIRE(state.rebuild(initial_points, 2, ref_box, cell_list_buffers));

    // this is within the skin distance (0.12 -> 0.95 is 0.17 with periodic
    // boundaries) and should not trigger a rebuild
    vesin::cpu::Vector small_displacement_points[] = {
        {0.12, 0.11, 0.31},
        {1.02, 0.11, 0.31},
    };
    auto small_displacement_box = vesin::cpu::BoundingBox(box_matrix, periodic);
    small_displacement_box.make_bounding_for(small_displacement_points, 2, options.cutoff);

    REQUIRE_FALSE(state.needs_rebuild(small_displacement_points, 2, small_displacement_box));

    // this is above the skin distance (0.95 -> 1.11 > 0.2) and should trigger a rebuild
    vesin::cpu::Vector large_displacement_points[] = {
        {0.95, 0.11, 0.31},
        {1.11, 0.11, 0.31},
    };
    auto large_displacement_box = vesin::cpu::BoundingBox(box_matrix, periodic);
    large_displacement_box.make_bounding_for(large_displacement_points, 2, options.cutoff);
    REQUIRE(state.needs_rebuild(large_displacement_points, 2, large_displacement_box));
}

TEST_CASE("Candidates with large periodic shifts are not cached") {
    auto options = VesinOptions();
    options.cutoff = 0.25;
    options.skin = 0.2;
    options.full = true;
    options.algorithm = VesinCellList;
    options.return_shifts = true;

    auto box_matrix = vesin::cpu::Matrix({{
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }});
    bool periodic[3] = {true, true, true};

    auto verlet_buffers = vesin::cpu::VerletBuffersCPU();
    auto state = vesin::cpu::VerletList(verlet_buffers);
    state.set_options(options);
    auto cell_list_buffers = vesin::cpu::CellListBuffersCPU();

    // the second point is wrapped back into the box with a shift of 600 along
    // x, which can not be packed in `VerletCandidates`
    vesin::cpu::Vector far_points[] = {
        {0.1, 0.1, 0.1},
        {600.2, 0.1, 0.1},
    };
    auto box = vesin::cpu::BoundingBox(box_matrix, periodic);
    box.make_bounding_for(far_points, 2, options.cutoff);
    REQUIRE_FALSE(state.rebuild(far_points, 2, box, cell_list_buffers));
    // the cache is not used, so we need to rebuild every time
    REQUIRE(state.needs_rebuild(far_points, 2, box));

    // points close to the box can be cached
    vesin::cpu::Vector close_points[] = {
        {0.1, 0.1, 0.1},
        {5.2, 0.1, 0.1},
    };
    box = vesin::cpu::BoundingBox(box_matrix, periodic);
    box.make_bounding_for(close_points, 2, options.cutoff);
    REQUIRE(state.rebuild(close_points, 2, box, cell_list_buffers));
    REQUIRE_FALSE(state.needs_rebuild(close_points, 2, box));
}
