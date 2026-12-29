#pragma once
#include <vector>

// Everything the detector found in one frame. Boxes are corners: x1, y1, x2, y2.
struct Detections {
    std::vector<float> boxes;       // 4 numbers per detection
    std::vector<float> scores;      // 1 per detection
    std::vector<float> classIds;    // 1 per detection
    size_t size() const { return scores.size();}
};

// Model output layout: (1, C, N) float32, channel-first.
// C = 4 + number of classes, N = number of candidate boxes.
// Channels 0..3 = cx, cy, w, h (pixels of the 640x640 letterboxed image);
// the other channels = one score per class.
// Keeps candidates whose best class score is > confThreshold, boxes converted to corners.

Detections decode(const float* output, int numChannels, int numCandidates, float confThreshold);

//Greedy class-aware NMS. Return the indices to keep, best score first
std::vector<int>nms(const Detections& d, double iouThreshold);

// Maps boxes from letterboxed-image pixels back to the original (or cropped) frame, and clips them.
void undoLetterbox(Detections& d, float scale, int padX, int padY, int origW, int origH);

// decode -> nms -> undoLetterbox, like postprocess() in python/postprocess.py
Detections postprocess(const float* output, int numChannels, int numCandidates, 
                        float scale, int padX, int padY, int origW, int origH,
                        float confThreshold, double iouThreshold);