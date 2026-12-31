#pragma once
#include <opencv2/core.hpp>

// A cheap handle to the full-resolution frame.
// cv::Mat is reference counted, so copying a FrameRef copies NO pixels:
// the frame stays alive for as long as someone holds a handle to it.
struct FrameRef {
    cv::Mat image;          // full frame, BGR
    long id = 0;            // frame number
    double timestamp = 0;   // seconds (steady clock)
};
