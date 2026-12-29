#include "tracker.hpp"
#include <algorithm>

namespace {

// corners -> center and size, and back (the Kalman filter works with center and size)
std::array<double, 4> xyxyToCxcywh(const std::array<double, 4>& b) {
    return {(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, b[2] - b[0], b[3] - b[1]};
}

std::array<double, 4> cxcywhToXyxy(const double* s) {
    const double cx = s[0], cy = s[1];
    const double w = std::max(s[2], 1.0), h = std::max(s[3], 1.0);     // keep the size positive
    return {cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0};
}

// car, motorcycle, bus, truck may match each other (a flipped label must not break a track)
bool isVehicle(int c) { return c == 2 || c == 3 || c == 5 || c == 7; }
bool sameGroup(int a, int b) { return a == b || (isVehicle(a) && isVehicle(b)); }

// Same arithmetic, same order, as iou_matrix in python/postprocess.py.
double iou(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    const double x1 = std::max(a[0], b[0]);
    const double y1 = std::max(a[1], b[1]);
    const double x2 = std::min(a[2], b[2]);
    const double y2 = std::min(a[3], b[3]);
    const double inter = std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1);
    const double areaA = (a[2] - a[0]) * (a[3] - a[1]);
    const double areaB = (b[2] - b[0]) * (b[3] - b[1]);
    const double uni = areaA + areaB - inter;
    return inter / std::max(uni, 1e-9);
}

struct Pair { double iou; int ti, di; };

}  // namespace

// ---------------------------------------------------------------- Track

Tracker::Track::Track(const std::array<double, 4>& box, int cls, double sc)
    : id(-1),
      kf(xyxyToCxcywh(box)[0], xyxyToCxcywh(box)[1], xyxyToCxcywh(box)[2], xyxyToCxcywh(box)[3]),
      classId(cls), score(sc), hits(1), missed(0) {
    votes.push_back({cls, sc});
}

std::array<double, 4> Tracker::Track::predict() {
    kf.predict();
    return cxcywhToXyxy(kf.state().data());
}

void Tracker::Track::update(const std::array<double, 4>& box, int cls, double sc) {
    kf.update(xyxyToCxcywh(box));
    bool found = false;
    for (auto& v : votes)
        if (v.first == cls) { v.second += sc; found = true; break; }
    if (!found) votes.push_back({cls, sc});

    // label with the most total score; on a tie the one seen first wins (like Python's max over a dict)
    int best = votes[0].first;
    double bestScore = votes[0].second;
    for (const auto& v : votes)
        if (v.second > bestScore) { best = v.first; bestScore = v.second; }
    classId = best;

    score = sc;
    hits += 1;
    missed = 0;
}

std::array<double, 4> Tracker::Track::box() const {
    return cxcywhToXyxy(kf.state().data());
}

// ---------------------------------------------------------------- Tracker

Tracker::Tracker(double iouThreshold, int maxMissed, int minHits, int tentativeMisses)
    : iouThreshold_(iouThreshold), maxMissed_(maxMissed),
      minHits_(minHits), tentativeMisses_(tentativeMisses) {}

std::vector<TrackedBox> Tracker::update(const std::vector<std::array<double, 4>>& boxes,
                                        const std::vector<double>& scores,
                                        const std::vector<int>& classIds) {
    drops_.clear();
    const int nt = static_cast<int>(tracks_.size());
    const int nd = static_cast<int>(boxes.size());

    // 1. PREDICT: every track guesses where its object is now
    std::vector<std::array<double, 4>> predicted;
    predicted.reserve(nt);
    for (auto& t : tracks_) predicted.push_back(t.predict());

    // 2. MATCH: all (track, detection) pairs with enough overlap and a compatible class
    std::vector<Pair> pairs;
    for (int ti = 0; ti < nt; ++ti)
        for (int di = 0; di < nd; ++di) {
            const double v = iou(predicted[ti], boxes[di]);
            if (v >= iouThreshold_ && sameGroup(tracks_[ti].classId, classIds[di]))
                pairs.push_back({v, ti, di});
        }
    // best IoU first. On equal IoU the LARGER track index, then the LARGER detection index,
    // wins: that is what Python's  pairs.sort(reverse=True)  on (iou, ti, di) tuples does.
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        if (a.iou != b.iou) return a.iou > b.iou;
        if (a.ti != b.ti) return a.ti > b.ti;
        return a.di > b.di;
    });

    std::vector<char> matchedT(nt, 0), matchedD(nd, 0);
    for (const Pair& p : pairs) {
        if (matchedT[p.ti] || matchedD[p.di]) continue;
        matchedT[p.ti] = 1;
        matchedD[p.di] = 1;
        // 3. UPDATE: the matched track blends the detection into its filter
        tracks_[p.ti].update(boxes[p.di], classIds[p.di], scores[p.di]);
    }

    // 4a. tracks not matched: the object was not seen this frame
    for (int ti = 0; ti < nt; ++ti)
        if (!matchedT[ti]) tracks_[ti].missed += 1;

    // 4b. detections not matched: new objects get a new track (no ID until confirmed)
    for (int di = 0; di < nd; ++di)
        if (!matchedD[di]) tracks_.emplace_back(boxes[di], classIds[di], scores[di]);

    // 5. drop tracks that were gone too long; unconfirmed ones go after a few misses
    std::vector<Track> kept;
    kept.reserve(tracks_.size());
    for (auto& t : tracks_) {
        const bool tooOld = t.missed > maxMissed_;
        const bool unconfirmedMiss = t.hits < minHits_ && t.missed > tentativeMisses_;
        if (tooOld || unconfirmedMiss) {
            if (t.id != -1) drops_.push_back({t.id, t.classId, t.hits, t.missed});
        } else {
            kept.push_back(std::move(t));
        }
    }
    tracks_ = std::move(kept);

    // 6. report: confirmed tracks seen this frame. A track gets its real ID the first time.
    std::vector<TrackedBox> out;
    for (auto& t : tracks_) {
        if (t.missed == 0 && t.hits >= minHits_) {
            if (t.id == -1) t.id = nextId_++;
            const std::array<double, 4> b = t.box();
            out.push_back({t.id, b[0], b[1], b[2], b[3], t.classId, t.score});
        }
    }
    return out;
}