#include "kalman.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace {

// Inverse of a 4x4 matrix (row-major) by Gauss-Jordan elimination with pivoting.
// S in the Kalman update is always positive-definite, so it can be inverted.
std::array<double, 16> inverse4(const std::array<double, 16>& S) {
    double a[4][8];                       // [ S | I ] -> [ I | S^-1 ]
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            a[i][j]     = S[i * 4 + j];
            a[i][j + 4] = (i == j) ? 1.0 : 0.0;
        }
    for (int col = 0; col < 4; ++col) {
        int pivot = col;                  // pick the row with the biggest number in this column
        for (int r = col + 1; r < 4; ++r)
            if (std::fabs(a[r][col]) > std::fabs(a[pivot][col])) pivot = r;
        if (std::fabs(a[pivot][col]) < 1e-12)
            throw std::runtime_error("BoxKalman: S matrix is singular");
        if (pivot != col)
            for (int j = 0; j < 8; ++j) std::swap(a[pivot][j], a[col][j]);
        const double d = a[col][col];
        for (int j = 0; j < 8; ++j) a[col][j] /= d;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            for (int j = 0; j < 8; ++j) a[r][j] -= f * a[col][j];
        }
    }
    std::array<double, 16> inv{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) inv[i * 4 + j] = a[i][j + 4];
    return inv;
}

}  // namespace

BoxKalman::BoxKalman(double cx, double cy, double w, double h,
                     double dt, double measNoise, double processNoise)
    : dt_(dt), r_(measNoise * measNoise), q_(processNoise) {
    x_ = {cx, cy, w, h, 0, 0, 0, 0};
    P_.fill(0.0);
    // P0 = diag(10, 10, 10, 10, 1000, 1000, 1000, 1000):
    // sure about the box we just saw, very unsure about its speed.
    for (int i = 0; i < 4; ++i) P_[i * 8 + i] = 10.0;
    for (int i = 4; i < 8; ++i) P_[i * 8 + i] = 1000.0;
}

// x = F x        P = F P F^T + Q
// F is the identity plus "position += speed * dt":  F[i][i+4] = dt for i = 0..3.
// Because F is that simple we apply it directly instead of multiplying 8x8 matrices.
void BoxKalman::predict() {
    for (int i = 0; i < 4; ++i) x_[i] += dt_ * x_[i + 4];

    std::array<double, 64> FP = P_;                       // F * P : rows 0..3 add dt * (row i+4)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j) FP[i * 8 + j] = P_[i * 8 + j] + dt_ * P_[(i + 4) * 8 + j];

    std::array<double, 64> P2 = FP;                       // (F P) * F^T : columns 0..3 add dt * (col j+4)
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) P2[i * 8 + j] = FP[i * 8 + j] + dt_ * FP[i * 8 + j + 4];

    for (int i = 0; i < 8; ++i) P2[i * 8 + i] += q_;      // + Q
    P_ = P2;
}

// surprise = z - H x          S = H P H^T + R          K = P H^T S^-1
// x = x + K surprise          P = (I - K H) P
// H = [ I 0 ] just picks the first four numbers, so H x is x[0..3],
// H P H^T is the top-left 4x4 block of P, and P H^T is the first four columns of P.
void BoxKalman::update(const std::array<double, 4>& z) {
    double surprise[4];
    for (int j = 0; j < 4; ++j) surprise[j] = z[j] - x_[j];

    std::array<double, 16> S{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) S[i * 4 + j] = P_[i * 8 + j] + (i == j ? r_ : 0.0);
    const std::array<double, 16> Sinv = inverse4(S);

    double K[8][4];                                       // K = (first 4 columns of P) * S^-1
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) sum += P_[i * 8 + k] * Sinv[k * 4 + j];
            K[i][j] = sum;
        }

    for (int i = 0; i < 8; ++i) {
        double add = 0.0;
        for (int j = 0; j < 4; ++j) add += K[i][j] * surprise[j];
        x_[i] += add;
    }

    std::array<double, 64> Pn = P_;                       // (I - K H) P : subtract K * (rows 0..3 of P)
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
            double sum = 0.0;
            for (int c = 0; c < 4; ++c) sum += K[i][c] * P_[c * 8 + j];
            Pn[i * 8 + j] = P_[i * 8 + j] - sum;
        }

    for (int i = 0; i < 8; ++i)                           // keep P symmetric
        for (int j = 0; j < 8; ++j) P_[i * 8 + j] = (Pn[i * 8 + j] + Pn[j * 8 + i]) / 2.0;
}