#ifndef VESIN_CUDA_GEOMETRY_CUH
#define VESIN_CUDA_GEOMETRY_CUH

#include "integer.cuh"

// Vector and box helpers shared by multiple kernels.

__device__ inline double3 operator-(const double3& a, const double3& b) {
    return make_double3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ inline double dot(const double3& a, const double3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ inline double3 cross(const double3& a, const double3& b) {
    return make_double3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ inline double norm(const double3& a) {
    return sqrt(dot(a, a));
}

__device__ inline double3 normalize(const double3& a) {
    double n = norm(a);
    return make_double3(a.x / n, a.y / n, a.z / n);
}

__device__ inline void invert_matrix(const double3 box[3], double3 inverse[3]) {
    double a = box[0].x;
    double b = box[0].y;
    double c = box[0].z;
    double d = box[1].x;
    double e = box[1].y;
    double f = box[1].z;
    double g = box[2].x;
    double h = box[2].y;
    double i = box[2].z;

    double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    double invdet = 1.0 / det;

    inverse[0] = make_double3(
        (e * i - f * h) * invdet,
        (c * h - b * i) * invdet,
        (b * f - c * e) * invdet
    );
    inverse[1] = make_double3(
        (f * g - d * i) * invdet,
        (a * i - c * g) * invdet,
        (c * d - a * f) * invdet
    );
    inverse[2] = make_double3(
        (d * h - e * g) * invdet,
        (b * g - a * h) * invdet,
        (a * e - b * d) * invdet
    );
}

// Replace the box vectors along non-periodic directions with an orthonormal
// completion of the periodic ones, so that the matrix can be inverted even when
// the caller left them zero or parallel (a 2D system given a zero third vector,
// say). Only periodic directions ever take a non-zero shift, so this does not
// change any output.
__device__ inline void regularize_box(double3 rows[3], const bool periodic[3]) {
    int32 n_periodic = 0;
    int32 periodic_idx_1 = -1;
    int32 periodic_idx_2 = -1;
    for (int32 d = 0; d < 3; d++) {
        if (periodic[d]) {
            n_periodic += 1;
            if (periodic_idx_1 == -1) {
                periodic_idx_1 = d;
            } else if (periodic_idx_2 == -1) {
                periodic_idx_2 = d;
            }
        }
    }

    if (n_periodic == 0) {
        rows[0] = make_double3(1.0, 0.0, 0.0);
        rows[1] = make_double3(0.0, 1.0, 0.0);
        rows[2] = make_double3(0.0, 0.0, 1.0);
    } else if (n_periodic == 1) {
        double3 a = rows[periodic_idx_1];
        double3 b = make_double3(0.0, 1.0, 0.0);
        if (abs(dot(normalize(a), b)) > 0.9) {
            b = make_double3(0.0, 0.0, 1.0);
        }
        double3 c = normalize(cross(a, b));
        b = normalize(cross(c, a));

        rows[(periodic_idx_1 + 1) % 3] = b;
        rows[(periodic_idx_1 + 2) % 3] = c;
    } else if (n_periodic == 2) {
        double3 a = rows[periodic_idx_1];
        double3 b = rows[periodic_idx_2];
        double3 c = normalize(cross(a, b));
        rows[3 - periodic_idx_1 - periodic_idx_2] = c;
    }
}

// Distances between opposite faces of the box with the given `rows`, i.e. the
// spacing of the lattice planes normal to each reciprocal vector.
__device__ inline void distances_between_faces(const double3 rows[3], double distances[3]) {
    double3 bc = cross(rows[1], rows[2]);
    double3 ca = cross(rows[2], rows[0]);
    double3 ab = cross(rows[0], rows[1]);

    distances[0] = abs(dot(rows[0], bc)) / norm(bc);
    distances[1] = abs(dot(rows[1], ca)) / norm(ca);
    distances[2] = abs(dot(rows[2], ab)) / norm(ab);
}

#endif // VESIN_CUDA_GEOMETRY_CUH
