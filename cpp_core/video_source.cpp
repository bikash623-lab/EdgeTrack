#include "video_source.hpp"
#include <chrono>
#include <opencv2/videoio.hpp>
#include <thread>


#ifdef __APPLE__
static const int kCameraApi = cv::CAP_AVFOUNDATION;   // Mac
#else
static const int kCameraApi = cv::CAP_V4L2;           // Linux / Jetson
#endif

VideoSource::VideoSource(int cameraIndex) : cap_(cameraIndex, kCameraApi) {}
VideoSource::VideoSource(const std::string& path) : cap_(path) {}

bool VideoSource::read(Frame& out) {
    if (!cap_.isOpened()) return false;

    cv::Mat img;
    bool ok = false;
    for (int t = 0; t < 10 && !ok; t++) {      // up to ~10 tries
        ok = cap_.read(img) && !img.empty();
        if (!ok) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    if (!ok) return false;

    out.image = img;
    out.id = nextId_++;
    out.timestamp = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    
    return true;

}