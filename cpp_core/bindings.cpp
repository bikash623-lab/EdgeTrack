#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstring>
#include <memory>
#include <string>
#include "capture_runner.hpp"
#include "video_source.hpp"

namespace py = pybind11;

// Copy a cv::Mat into a NumPy array (H, W, C)
static py::array_t<uint8_t> toNumpy(const cv::Mat& m) {
    cv::Mat c = m.isContinuous() ? m : m.clone();
    py::array_t<uint8_t> arr({c.rows, c.cols, c.channels()});
    std::memcpy(arr.mutable_data(), c.data, c.total() * c.elemSize());
    return arr;
}

PYBIND11_MODULE(vision_core, m) {
    py::class_<CaptureRunner>(m, "Capture")
        // webcam: live, drops oldest frames when behind
        .def(py::init([](int camera, int size) {
            return std::make_unique<CaptureRunner>(
                std::make_unique<VideoSource>(camera), size, true);
        }), py::arg("camera"), py::arg("size") = 640)
        // video file: keeps every frame
        .def(py::init([](const std::string& path, int size) {
            return std::make_unique<CaptureRunner>(
                std::make_unique<VideoSource>(path), size, false);
        }), py::arg("path"), py::arg("size") = 640)
        .def("start", &CaptureRunner::start)
        .def("stop", &CaptureRunner::stop)
        .def("finished", &CaptureRunner::finished)
        .def("get", [](CaptureRunner& self, int timeoutMs) -> py::object {
            std::optional<ProcessedFrame> p;
            {
                py::gil_scoped_release release;   // don't freeze Python while waiting
                p = self.get(timeoutMs);
            }
            if (!p) return py::none();
            py::dict d;
            d["image"] = toNumpy(p->image);
            d["id"] = p->id;
            d["timestamp"] = p->timestamp;
            d["orig_w"] = p->origW;
            d["orig_h"] = p->origH;
            d["scale"] = p->scale;
            d["pad_x"] = p->padX;
            d["pad_y"] = p->padY;
            return d;
        }, py::arg("timeout_ms") = 1000);
}