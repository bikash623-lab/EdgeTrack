#pragma once
#include <array>
#include <map>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "frame_ref.hpp"
#include "tracker.hpp"      // TrackedBox

struct CropInfo {
    long frame;         // frame the best crop came from
    double score;       // detector confidence in that frame
    double quality;     // score * sqrt(area) * edge factor * sharpness factor
    double sharpness;   // blur measure of the best crop (bigger = sharper)
    int classId;        // latest class of the track
    int seen;           // frames this track was reported in so far
};

// Keeps, for every track ID, the best picture of that object seen so far, and saves it
// as a JPEG when the track ends:
//
//     <dir>/<class name>/id_<id>.jpg      and one line per saved crop in  <dir>/crops.csv
//
// "Best" = highest  confidence * sqrt(box area) * edge factor * sharpness factor
//   edge factor      0.5 when the box touches the edge of the area the model can see
//                    (the object is probably cut off there), else 1
//   sharpness factor s / (s + K), between 0 and 1, where s is the variance of the Laplacian
//                    of the crop shrunk to at most 96 px wide (a blur measure: blurry = small s).
//                    A crop much sharper than K barely gains; a blurry one loses a lot.
//                    K = 0 switches sharpness off.
class BestCropStore {
public:
    // region = x1, y1, x2, y2 of the area the model sees, in full-frame pixels
    //          (all zeros = the whole frame).
    BestCropStore(const std::string& dir, const std::array<int, 4>& region,
                  const std::vector<std::string>& classNames, double sharpnessK = 50.0);

    // Call once per frame with the tracks the tracker reported for that frame.
    void update(const FrameRef& frame, const std::vector<TrackedBox>& tracks);

    // The track ended: write its best crop to disk and forget it.
    // Returns the file path, or "" if there was nothing to save.
    std::string finish(int id);
    std::vector<std::string> finishAll();           // call at the end of the stream

    bool info(int id, CropInfo& out) const;
    const cv::Mat* bestCrop(int id) const;          // the crop in memory, or nullptr
    int size() const { return static_cast<int>(entries_.size()); }

private:
    struct Entry {
        cv::Mat crop;
        double quality = -1.0;
        double score = 0.0;
        double sharpness = 0.0;
        long bestFrame = -1;
        int classId = 0;
        int seen = 0;
        long firstFrame = 0, lastFrame = 0;
        double firstTs = 0, lastTs = 0;
    };

    std::string className(int classId) const;

    std::string dir_;
    std::array<int, 4> region_;
    std::vector<std::string> classNames_;
    double sharpnessK_;
    std::map<int, Entry> entries_;
    bool csvReady_ = false;
};
