#include "annotate.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

// One color per class number (BGR). Same table in python/annotate.py.
const cv::Scalar kColors[] = {
    cv::Scalar(86, 180, 233),   // 0
    cv::Scalar(115, 158, 0),    // 1
    cv::Scalar(167, 121, 204),  // 2
    cv::Scalar(66, 159, 230),   // 3
    cv::Scalar(178, 114, 0),    // 4
    cv::Scalar(0, 94, 213),     // 5
    cv::Scalar(143, 143, 143),  // 6
    cv::Scalar(55, 100, 240),   // 7
};
const int kNumColors = static_cast<int>(sizeof(kColors) / sizeof(kColors[0]));

int roundHalfUp(double v) { return static_cast<int>(std::floor(v + 0.5)); }   // same as Python

}  // namespace

std::vector<uint8_t> annotateJpeg(const FrameRef& frame, const std::vector<TrackedBox>& tracks,
                                  const std::vector<std::string>& classNames,
                                  const std::array<int, 4>& region, int outWidth, int quality) {
    const cv::Mat& image = frame.image;
    if (image.empty() || image.type() != CV_8UC3)
        throw std::invalid_argument("annotateJpeg: expected a non-empty BGR (8-bit, 3 channel) frame");

    // 1. the area to show
    int rx1 = region[0], ry1 = region[1], rx2 = region[2], ry2 = region[3];
    if (rx2 <= rx1 || ry2 <= ry1) { rx1 = 0; ry1 = 0; rx2 = image.cols; ry2 = image.rows; }
    rx1 = std::max(0, std::min(rx1, image.cols - 1));
    ry1 = std::max(0, std::min(ry1, image.rows - 1));
    rx2 = std::max(rx1 + 1, std::min(rx2, image.cols));
    ry2 = std::max(ry1 + 1, std::min(ry2, image.rows));
    const cv::Mat view = image(cv::Rect(rx1, ry1, rx2 - rx1, ry2 - ry1));      // no pixels copied

    // 2. shrink first, then draw: drawing on the small picture is much cheaper
    int w = view.cols, h = view.rows;
    double scale = 1.0;
    if (outWidth > 0 && outWidth < view.cols) {
        scale = static_cast<double>(outWidth) / view.cols;
        w = outWidth;
        h = std::max(1, roundHalfUp(view.rows * scale));
    }
    cv::Mat small;
    if (scale < 1.0) cv::resize(view, small, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    else small = view.clone();

    // 3. boxes and labels
    for (const TrackedBox& t : tracks) {
        const int x1 = std::max(0, std::min(w - 1, roundHalfUp((t.x1 - rx1) * scale)));
        const int y1 = std::max(0, std::min(h - 1, roundHalfUp((t.y1 - ry1) * scale)));
        const int x2 = std::max(0, std::min(w - 1, roundHalfUp((t.x2 - rx1) * scale)));
        const int y2 = std::max(0, std::min(h - 1, roundHalfUp((t.y2 - ry1) * scale)));
        if (x2 <= x1 || y2 <= y1) continue;                                      // outside the picture

        const cv::Scalar color = kColors[((t.classId % kNumColors) + kNumColors) % kNumColors];
        cv::rectangle(small, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);

        const std::string name = (t.classId >= 0 && t.classId < static_cast<int>(classNames.size()))
                                     ? classNames[t.classId] : std::to_string(t.classId);
        const std::string label = std::to_string(t.id) + " " + name + " " +
                                  std::to_string(roundHalfUp(t.score * 100.0)) + "%";
        int baseline = 0;
        const cv::Size text = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        const int boxH = text.height + baseline + 4;
        int top = y1 - boxH;                                                       // above the box...
        if (top < 0) top = y1;                                                     // ...or inside it at the top of the picture
        const int left = std::min(x1, std::max(0, w - text.width - 6));
        cv::rectangle(small, cv::Rect(left, top, text.width + 6, boxH), color, cv::FILLED);
        cv::putText(small, label, cv::Point(left + 3, top + text.height + 1),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }

    // 4. JPEG
    std::vector<uint8_t> jpeg;
    if (!cv::imencode(".jpg", small, jpeg, {cv::IMWRITE_JPEG_QUALITY, quality}))
        throw std::runtime_error("annotateJpeg: JPEG encoding failed");
    return jpeg;
}
