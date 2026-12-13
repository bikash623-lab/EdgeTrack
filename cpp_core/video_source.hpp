#pragma once
#include "frame_source.hpp"
#include <opencv2/videoio.hpp>
#include <string>

class VideoSource : public FrameSource{
public:
    explicit VideoSource(int cameraIndex);
    explicit VideoSource(const std::string& path);
    bool read(Frame& out) override;

private:
    cv::VideoCapture cap_;
    long nextId_ = 0;
};

