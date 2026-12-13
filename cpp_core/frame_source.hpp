#pragma once
#include <opencv2/opencv.hpp>

struct Frame{
    cv::Mat image;
    long id = 0; // frame number, tracking needs the order
    double timestamp = 0; // second
};

class FrameSource{
public:
    virtual ~FrameSource() = default;
    virtual bool read(Frame& out) = 0; // false = no more frames
};