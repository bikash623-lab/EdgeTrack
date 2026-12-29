// Python interface for the tracking classes. Kept in its own file so bindings.cpp
// only needs one line. Called from PYBIND11_MODULE in bindings.cpp.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "kalman.hpp"
#include "tracker.hpp"

namespace py = pybind11;

namespace {

// Wraps the tracker. print_drops = true: DROP lines go to Python's stdout, like the Python tracker.
// print_drops = false: drops are kept until take_drops() is called (used by the tests).
struct PyTracker {
    Tracker core;
    bool printDrops;
    PyTracker(double iou, int maxMissed, int minHits, int tentative, bool print)
        : core(iou, maxMissed, minHits, tentative), printDrops(print) {}
};

using DArr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using IArr = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

py::tuple dropToTuple(const DropEvent& d) {
    return py::make_tuple(d.id, d.classId, d.hits, d.missed);
}

py::list trackerUpdate(PyTracker& self, DArr boxes, DArr scores, IArr classIds) {
    const size_t n = static_cast<size_t>(scores.size());
    if (static_cast<size_t>(classIds.size()) != n || static_cast<size_t>(boxes.size()) != 4 * n)
        throw std::invalid_argument("update: boxes must be (n,4), scores (n,), class_ids (n,)");

    std::vector<std::array<double, 4>> b(n);
    std::vector<double> s(n);
    std::vector<int> c(n);
    const double* bp = boxes.data();
    const double* sp = scores.data();
    const int64_t* cp = classIds.data();
    for (size_t i = 0; i < n; ++i) {
        b[i] = {bp[4 * i], bp[4 * i + 1], bp[4 * i + 2], bp[4 * i + 3]};
        s[i] = sp[i];
        c[i] = static_cast<int>(cp[i]);
    }

    std::vector<TrackedBox> out;
    {
        py::gil_scoped_release noGil;            // pure C++ work, Python can run meanwhile
        out = self.core.update(b, s, c);
    }

    if (self.printDrops)
        for (const DropEvent& d : self.core.takeDrops())
            py::print("DROP track", d.id, "class", d.classId, "hits", d.hits, "missed", d.missed);

    py::list result;
    for (const TrackedBox& t : out)
        result.append(py::make_tuple(t.id, t.x1, t.y1, t.x2, t.y2, t.classId, t.score));
    return result;
}

}  // namespace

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

    py::class_<PyTracker>(m, "Tracker")
        .def(py::init<double, int, int, int, bool>(),
             py::arg("iou_threshold") = 0.3, py::arg("max_missed") = 45,
             py::arg("min_hits") = 3, py::arg("tentative_misses") = 2,
             py::arg("print_drops") = true)
        .def("update", &trackerUpdate, py::arg("boxes"), py::arg("scores"), py::arg("class_ids"))
        .def("take_drops", [](PyTracker& self) {
            py::list l;
            for (const DropEvent& d : self.core.takeDrops()) l.append(dropToTuple(d));
            return l;
        })
        .def_property_readonly("num_tracks", [](const PyTracker& self) { return self.core.numTracks(); })
        .def_property_readonly("next_id", [](const PyTracker& self) { return self.core.nextId(); });
}