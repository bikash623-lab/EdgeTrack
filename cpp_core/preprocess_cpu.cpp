#include "preprocess_cpu.hpp"
#include <cstddef>
#include <cstdint>

void bgrToTensor(const cv::Mat &bgr, float *dst){
    const int h = bgr.rows, w = bgr.cols;
    const size_t plane = (size_t)h * w;
    float* rPlane = dst;        //channel 0 = red
    float* gPlane = dst + plane; //channel 1 = green
    float* bPlane = dst + 2 * plane; // channel 2 = blue

    for (int y = 0; y < h; y++){
        const uint8_t* row = bgr.ptr<uint8_t>(y);       // pixels are sorted B, G, R
        const size_t off = (size_t)y * w;
        for(int x = 0; x < w; x++){
            bPlane[off + x] = row[3 * x + 0] / 255.0f;
            gPlane[off + x] = row[3 * x + 1] / 255.0f;
            rPlane[off + x] = row[3 * x + 2] / 255.0f;
        }
    }
}