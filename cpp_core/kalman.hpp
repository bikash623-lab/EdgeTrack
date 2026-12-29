#pragma once
#include <array>

// Kalman filter for ONE box. Same maths as python/kalman.py (box_tracker).
//
//   state x = [cx, cy, w, h, vcx, vcy, vw, vh]     (8 numbers: where it is + how fast it changes)
//   we measure [cx, cy, w, h]                      (4 numbers: what the detector gives us)
//
// Everything is plain double, like NumPy, and the matrices are tiny and fixed-size,
// so no matrix library is needed.
class BoxKalman {
public:
    BoxKalman(double cx, double cy, double w, double h,
              double dt = 1.0, double measNoise = 8.0, double processNoise = 0.5);

    void predict();                              // move the state one frame forward, doubt grows
    void update(const std::array<double, 4>& z); // blend in a measurement from the detector

    const std::array<double, 8>&  state() const { return x_; }
    const std::array<double, 64>& covariance() const { return P_; }   // 8x8, row by row

private:
    double dt_;     // time step (1 frame)
    double r_;      // measurement noise variance  (= measNoise^2), R = r_ * I
    double q_;      // process noise,                              Q = q_ * I
    std::array<double, 8>  x_;
    std::array<double, 64> P_;
};