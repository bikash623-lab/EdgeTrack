// Python interface for annotate_jpeg. Called from bindTracking (bindings_tracker.cpp).
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <string>
#include <tuple>
#include <vector>
#include "annotate.hpp"

namespace py = pybind11;

// the tuples the tracker returns: (id, x1, y1, x2, y2, class, score)
using AnnTrackTuple = std::tuple<int, double, double, double, double, int, double>;

void bindAnnotate(py::module_& m) {
    m.def("annotate_jpeg", [](const FrameRef& frame, const std::vector<AnnTrackTuple>& tracks,
                              const std::vector<std::string>& classNames,
                              const std::array<int, 4>& region, int width, int quality) {
        std::vector<TrackedBox> t;
        t.reserve(tracks.size());
        for (const AnnTrackTuple& x : tracks)
            t.push_back({std::get<0>(x), std::get<1>(x), std::get<2>(x), std::get<3>(x),
                         std::get<4>(x), std::get<5>(x), std::get<6>(x)});
        std::vector<uint8_t> jpeg;
        {
            py::gil_scoped_release noGil;        // resize + draw + encode: Python can run meanwhile
            jpeg = annotateJpeg(frame, t, classNames, region, width, quality);
        }
        return py::bytes(reinterpret_cast<const char*>(jpeg.data()), jpeg.size());
    }, py::arg("frame"), py::arg("tracks"), py::arg("class_names") = std::vector<std::string>{},
       py::arg("region") = std::array<int, 4>{0, 0, 0, 0}, py::arg("width") = 640,
       py::arg("quality") = 80);
}
