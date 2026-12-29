#include <pybind11/cast.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstring>
#include <memory>
#include <string>
#include "capture_runner.hpp"
#include "video_source.hpp"
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

// Copy a cv::Mat into a NumPy array (H, W, C)
static py::array_t<uint8_t> toNumpy(const cv::Mat& m) {
    cv::Mat c = m.isContinuous() ? m : m.clone();
    py::array_t<uint8_t> arr({c.rows, c.cols, c.channels()});
    std::memcpy(arr.mutable_data(), c.data, c.total() * c.elemSize());
    return arr;
}

// Copy the float tensor into a NumPy array shaped (1, 3, size, size)
static py::array_t<float> tensorToNumpy(const std::vector<float>& v, int size) {
    py::array_t<float> arr({1, 3, size, size});
    std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(float));
    return arr;
}

// crop = [x1, y1, x2, y2] in full-frame pixels; an empty list means no crop
static cv::Rect toRect(const std::vector<int>& c) {
    if (c.empty()) return cv::Rect();
    if (c.size() != 4) throw std::invalid_argument("crop must be [x1, y1, x2, y2]");
    return cv::Rect(c[0], c[1], c[2] - c[0], c[3] - c[1]);
}

PYBIND11_MODULE(vision_core, m) {
    
    py::module_::import("numpy");
    { py::array_t<uint8_t> warmUp(1); (void)warmUp; }   // also sets up pybind11's NumPy link now
    py::class_<CaptureRunner>(m, "Capture")
        // webcam: live, drops oldest frames when behind
        .def(py::init([](int camera, int size, const std::vector<int>& crop, bool tensor) {
            return std::make_unique<CaptureRunner>(
                std::make_unique<VideoSource>(camera), size, true, toRect(crop), tensor);
        }), py::arg("camera"), py::arg("size") = 640, py::arg("crop") = std::vector<int>{}, py::arg("tensor") = false)
        
        // video file: keeps every frame
        .def(py::init([](const std::string& path, int size, const std::vector<int>& crop, bool tensor) {
            return std::make_unique<CaptureRunner>(
                std::make_unique<VideoSource>(path), size, false, toRect(crop), tensor);
        }), py::arg("path"), py::arg("size") = 640, py::arg("crop") = std::vector<int>{}, py::arg("tensor") = false)

        .def("start", &CaptureRunner::start)
        .def("stop", &CaptureRunner::stop)
        .def("finished", &CaptureRunner::finished)
        .def("get", [](CaptureRunner& self, int timeoutMs, bool withOriginal) -> py::object {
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
            d["view_w"] = p->viewW;
            d["view_h"] = p->viewH;
            d["crop_x"] = p->cropX;
            d["crop_y"] = p->cropY;
            d["scale"] = p->scale;
            d["pad_x"] = p->padX;
            d["pad_y"] = p->padY;
            if (withOriginal) d["original"] = toNumpy(p->original);   // extra copy, only if asked
            if (!p->tensor.empty()) d["tensor"] = tensorToNumpy(p->tensor, p->image.rows);
            return d;
        }, py::arg("timeout_ms") = 1000, py::arg("with_original") = false);
}