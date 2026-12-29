
// Python interface for the tracking classes. Kept in its own file so bindings.cpp
// only needs one new line. Called from PYBIND11_MODULE in bindings.cpp.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include "kalman.hpp"

namespace py = pybind11;

void bindTracking(py::module_& m) {
    py::class_<BoxKalman>(m, "KalmanBox")
        .def(py::init<double, double, double, double, double, double, double>(),
             py::arg("cx"), py::arg("cy"), py::arg("w"), py::arg("h"),
             py::arg("dt") = 1.0, py::arg("meas_noise") = 8.0, py::arg("process_noise") = 0.5)
        .def("predict", &BoxKalman::predict)
        .def("update", [](BoxKalman& self, const std::array<double, 4>& z) { self.update(z); },
             py::arg("z"))
        .def_property_readonly("state", [](const BoxKalman& self) {
            return py::array_t<double>({8}, {sizeof(double)}, self.state().data());   // copy, shape (8,)
        })
        .def_property_readonly("cov", [](const BoxKalman& self) {
            return py::array_t<double>({8, 8}, {8 * sizeof(double), sizeof(double)},
                                       self.covariance().data());                      // copy, shape (8, 8)
        });
}
