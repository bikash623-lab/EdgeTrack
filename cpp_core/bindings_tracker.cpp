// Python interface for the tracking classes (Kalman filter, tracker) and the best-crop store.
// Kept in its own file so bindings.cpp only needs a few lines. Called from PYBIND11_MODULE.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "best_crop.hpp"
#include "frame_ref.hpp"
#include "kalman.hpp"
#include "tracker.hpp"

namespace py = pybind11;

void bindAnnotate(py::module_& m);      // bindings_annotate.cpp

namespace {

// Wraps the tracker. print_drops = true: DROP lines go to Python's stdout, like the Python tracker.
// print_drops = false: drops are kept until take_drops() is called (the pipeline and the tests use this).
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

// the tuples the tracker returns: (id, x1, y1, x2, y2, class, score)
using TrackTuple = std::tuple<int, double, double, double, double, int, double>;

}  // namespace

void bindTracking(py::module_& m) {
    bindAnnotate(m);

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

    // ---- full-resolution frame handle: Capture.get() puts one under the key "frame"
    py::class_<FrameRef>(m, "FrameRef")
        .def_property_readonly("id", [](const FrameRef& f) { return f.id; })
        .def_property_readonly("timestamp", [](const FrameRef& f) { return f.timestamp; })
        .def_property_readonly("shape", [](const FrameRef& f) {
            return py::make_tuple(f.image.rows, f.image.cols, f.image.channels());
        });

    // For tests: make a FrameRef from a (H, W, 3) uint8 NumPy array (the pixels are copied).
    m.def("frame_from_array", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> a,
                                 long id, double timestamp) {
        if (a.ndim() != 3 || a.shape(2) != 3)
            throw std::invalid_argument("frame_from_array: expected an (H, W, 3) uint8 array");
        cv::Mat view(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_8UC3,
                     const_cast<uint8_t*>(a.data()));
        FrameRef f;
        f.image = view.clone();
        f.id = id;
        f.timestamp = timestamp;
        return f;
    }, py::arg("image"), py::arg("id") = 0, py::arg("timestamp") = 0.0);

    // ---- best crop per track
    py::class_<BestCropStore>(m, "BestCropStore")
        .def(py::init<std::string, std::array<int, 4>, std::vector<std::string>, double>(),
             py::arg("dir"), py::arg("region") = std::array<int, 4>{0, 0, 0, 0},
             py::arg("class_names") = std::vector<std::string>{}, py::arg("sharpness_k") = 50.0)
        .def("update", [](BestCropStore& self, const FrameRef& frame,
                          const std::vector<TrackTuple>& tracks) {
            std::vector<TrackedBox> t;
            t.reserve(tracks.size());
            for (const TrackTuple& x : tracks)
                t.push_back({std::get<0>(x), std::get<1>(x), std::get<2>(x), std::get<3>(x),
                             std::get<4>(x), std::get<5>(x), std::get<6>(x)});
            py::gil_scoped_release noGil;
            self.update(frame, t);
        }, py::arg("frame"), py::arg("tracks"))
        .def("finish", [](BestCropStore& self, int id) {
            py::gil_scoped_release noGil;            // writing a file: let Python run meanwhile
            return self.finish(id);
        }, py::arg("track_id"))
        .def("finish_all", [](BestCropStore& self) {
            py::gil_scoped_release noGil;
            return self.finishAll();
        })
        .def("best_crop", [](const BestCropStore& self, int id) -> py::object {
            const cv::Mat* c = self.bestCrop(id);
            if (!c) return py::none();
            py::array_t<uint8_t> arr({c->rows, c->cols, c->channels()});
            for (int r = 0; r < c->rows; ++r)
                std::memcpy(arr.mutable_data(r, 0, 0), c->ptr(r), static_cast<size_t>(c->cols) * c->channels());
            return std::move(arr);
        }, py::arg("track_id"))
        .def("info", [](const BestCropStore& self, int id) -> py::object {
            CropInfo i;
            if (!self.info(id, i)) return py::none();
            py::dict d;
            d["frame"] = i.frame;
            d["score"] = i.score;
            d["quality"] = i.quality;
            d["sharpness"] = i.sharpness;
            d["class_id"] = i.classId;
            d["seen"] = i.seen;
            return std::move(d);
        }, py::arg("track_id"))
        .def("__len__", &BestCropStore::size);
}
