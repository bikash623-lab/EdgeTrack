#pragma once
#include <opencv2/core.hpp>

// BGR uint8 image (H * W * 3) -> RGB float32, channels first (CHW)
// dct must have room for 3 * H * W floats

void bgrToTensor(const cv::Mat& bgr, float* dst);