#include "postprocess.hpp"
#include <algorithm>
#include <numeric>

Detections decode(const float* out, int C, int N, float confThreshold){
    Detections d;
    const int numClasses = C - 4;
    if (numClasses < 1 || N < 1) return d;

    // Best class score and class id for every candidate.
    // One class row (N numbers in a row) at a time: reads memory in order, so it is fast.

    std::vector<float> best(out + 4 * (size_t)N, out + 5 * (size_t)N);  // start with class 0
    std::vector<int> bestClass(N, 0);
    for (int c = 1; c < numClasses; c++){
        const float* row = out + (size_t)(4 + c) * N;
        for (int i = 0; i < N; i++){
            if (row[i] > best[i]) {best[i] = row[i]; bestClass[i] = c;}     // // strict: first max wins
        }
    }

    for (int i = 0; i < N; i++){
        if(!(best[i] > confThreshold)) continue;
        const float cx = out[i];
        const float cy = out[(size_t)N + i];
        const float w = out[2 * (size_t)N + i];
        const float h = out[3 * (size_t)N + i];
        d.boxes.push_back(cx - w / 2);
        d.boxes.push_back(cy - h / 2);
        d.boxes.push_back(cx + w / 2);
        d.boxes.push_back(cy + h / 2);
        d.scores.push_back(best[i]);
        d.classIds.push_back(bestClass[i]);
    }
    return d;
}



// IoU of two corner boxes. Done in double on purpose: the Python version runs in float64,
// so the keep/drop decisions come out exactly the same.
static double iou(const float* a, const float* b) {
    const double x1 = std::max<double>(a[0], b[0]);
    const double y1 = std::max<double>(a[1], b[1]);
    const double x2 = std::min<double>(a[2], b[2]);
    const double y2 = std::min<double>(a[3], b[3]);
    const double inter = std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1);
    const double areaA = ((double)a[2] - a[0]) * ((double)a[3] - a[1]);
    const double areaB = ((double)b[2] - b[0]) * ((double)b[3] - b[1]);
    const double uni = areaA + areaB - inter;
    return inter / std::max(uni, 1e-9);
}


std::vector<int> nms(const Detections& d, double iouThreshold) {
    const int n = (int)d.size();
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    // best score first; stable, so ties keep their input order (like mergesort in Python)
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return d.scores[a] > d.scores[b]; });

    std::vector<char> suppressed(n, 0);
    std::vector<int> keep;
    for (int oi = 0; oi < n; oi++) {
        const int cur = order[oi];
        if (suppressed[cur]) continue;
        keep.push_back(cur);
        for (int oj = oi + 1; oj < n; oj++) {
            const int other = order[oj];
            if (suppressed[other] || d.classIds[other] != d.classIds[cur]) continue;
            if (iou(&d.boxes[4 * cur], &d.boxes[4 * other]) > iouThreshold) suppressed[other] = 1;
        }
    }
    return keep;
}


void undoLetterbox(Detections& d, float scale, int padX, int padY, int origW, int origH) {
    for (size_t i = 0; i < d.size(); i++) {
        float* b = &d.boxes[4 * i];
        b[0] = std::min(std::max((b[0] - padX) / scale, 0.0f), (float)origW);   // x1
        b[1] = std::min(std::max((b[1] - padY) / scale, 0.0f), (float)origH);   // y1
        b[2] = std::min(std::max((b[2] - padX) / scale, 0.0f), (float)origW);   // x2
        b[3] = std::min(std::max((b[3] - padY) / scale, 0.0f), (float)origH);   // y2
    }
}

Detections postprocess(const float* output, int numChannels, int numCandidates,
                       float scale, int padX, int padY, int origW, int origH,
                       float confThreshold, double iouThreshold) {
    Detections d = decode(output, numChannels, numCandidates, confThreshold);
    if (d.size() == 0) return d;

    Detections kept;
    for (int i : nms(d, iouThreshold)) {
        kept.boxes.insert(kept.boxes.end(), d.boxes.begin() + 4 * i, d.boxes.begin() + 4 * i + 4);
        kept.scores.push_back(d.scores[i]);
        kept.classIds.push_back(d.classIds[i]);
    }
    undoLetterbox(kept, scale, padX, padY, origW, origH);
    return kept;
}