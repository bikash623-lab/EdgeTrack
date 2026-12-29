#pragma once
#include <array>
#include <utility>
#include <vector>
#include "kalman.hpp"

// Multi-object tracker. Same logic, same order of steps and same tie-breaking as
// python/tracker.py, so both give the same IDs on the same detections.

struct TrackedBox {            // one confirmed track seen this frame
    int id;
    double x1, y1, x2, y2;
    int classId;
    double score;
};

struct DropEvent {             // a track that had an ID and was just removed
    int id, classId, hits, missed;
};

class Tracker {
public:
    Tracker(double iouThreshold = 0.3, int maxMissed = 45, int minHits = 3, int tentativeMisses = 2);

    // boxes are xyxy in full-frame pixels. The three vectors have the same length.
    std::vector<TrackedBox> update(const std::vector<std::array<double, 4>>& boxes,
                                   const std::vector<double>& scores,
                                   const std::vector<int>& classIds);

    std::vector<DropEvent> takeDrops();           // returns the drops recorded so far and clears them
    int numTracks() const { return static_cast<int>(tracks_.size()); }
    int nextId() const { return nextId_; }

private:
    struct Track {
        Track(const std::array<double, 4>& box, int classId, double score);
        std::array<double, 4> predict();                                        // move forward, return xyxy
        void update(const std::array<double, 4>& box, int classId, double score);
        std::array<double, 4> box() const;                                      // current xyxy

        bool hasId = false;      // false = not confirmed yet ("None" in Python)
        int id = 0;
        BoxKalman kf;
        int classId;
        double score;
        std::vector<std::pair<int, double>> votes;   // total score per class, in the order first seen
        int hits = 1;            // frames it was really detected
        int missed = 0;          // frames in a row without a detection
    };

    double iouThreshold_;
    int maxMissed_, minHits_, tentativeMisses_;
    std::vector<Track> tracks_;
    int nextId_ = 1;
    std::vector<DropEvent> drops_;
};