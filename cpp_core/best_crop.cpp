#include "best_crop.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sys/stat.h>
#include <opencv2/imgcodecs.hpp>

namespace {

const int kEdgeMargin = 4;      // a box this close to the edge of the view counts as "cut"

// mkdir -p, without std::filesystem (the Nano's g++ 7 does not have it)
void makeDirs(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '/') {
            if (!cur.empty()) ::mkdir(cur.c_str(), 0755);   // fails harmlessly if it already exists
        }
        if (i < path.size()) cur += path[i];
    }
}

bool fileHasContent(const std::string& path) {
    std::ifstream f(path.c_str());
    return f.good() && f.peek() != std::ifstream::traits_type::eof();
}

}  // namespace

BestCropStore::BestCropStore(const std::string& dir, const std::array<int, 4>& region,
                             const std::vector<std::string>& classNames)
    : dir_(dir), region_(region), classNames_(classNames) {
    while (dir_.size() > 1 && dir_.back() == '/') dir_.pop_back();
    makeDirs(dir_);
    csvReady_ = fileHasContent(dir_ + "/crops.csv");
}

std::string BestCropStore::className(int classId) const {
    std::string name;
    if (classId >= 0 && classId < static_cast<int>(classNames_.size())) name = classNames_[classId];
    else name = "class_" + std::to_string(classId);
    for (char& c : name)
        if (c == ' ' || c == '/') c = '_';
    return name;
}

void BestCropStore::update(const FrameRef& frame, const std::vector<TrackedBox>& tracks) {
    const int W = frame.image.cols, H = frame.image.rows;
    std::array<int, 4> region = region_;
    if (region[2] <= region[0] || region[3] <= region[1]) region = {0, 0, W, H};

    for (const TrackedBox& t : tracks) {
        Entry& e = entries_[t.id];
        if (e.seen == 0) { e.firstFrame = frame.id; e.firstTs = frame.timestamp; }
        e.seen += 1;
        e.classId = t.classId;
        e.lastFrame = frame.id;
        e.lastTs = frame.timestamp;

        // the box, clipped to the picture, as whole pixels
        const int x1 = std::max(0, static_cast<int>(std::floor(t.x1)));
        const int y1 = std::max(0, static_cast<int>(std::floor(t.y1)));
        const int x2 = std::min(W, static_cast<int>(std::ceil(t.x2)));
        const int y2 = std::min(H, static_cast<int>(std::ceil(t.y2)));
        if (x2 - x1 < 2 || y2 - y1 < 2) continue;

        const bool cut = t.x1 <= region[0] + kEdgeMargin || t.y1 <= region[1] + kEdgeMargin ||
                         t.x2 >= region[2] - kEdgeMargin || t.y2 >= region[3] - kEdgeMargin;
        const double area = static_cast<double>(x2 - x1) * (y2 - y1);
        const double quality = t.score * std::sqrt(area) * (cut ? 0.5 : 1.0);

        if (quality > e.quality) {                 // only copy pixels when this frame is the best so far
            e.quality = quality;
            e.score = t.score;
            e.bestFrame = frame.id;
            e.crop = frame.image(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
        }
    }
}

std::string BestCropStore::finish(int id) {
    auto it = entries_.find(id);
    if (it == entries_.end()) return "";
    Entry e = std::move(it->second);
    entries_.erase(it);
    if (e.crop.empty()) return "";

    const std::string folder = dir_ + "/" + className(e.classId);
    makeDirs(folder);
    const std::string path = folder + "/id_" + std::to_string(id) + ".jpg";
    if (!cv::imwrite(path, e.crop, {cv::IMWRITE_JPEG_QUALITY, 90})) return "";

    std::ofstream csv((dir_ + "/crops.csv").c_str(), std::ios::app);
    if (!csvReady_) {
        csv << "track_id,class,seen,best_score,best_frame,first_frame,last_frame,first_ts,last_ts,path\n";
        csvReady_ = true;
    }
    char line[512];
    std::snprintf(line, sizeof(line), "%d,%s,%d,%.3f,%ld,%ld,%ld,%.3f,%.3f,%s\n", id,
                  className(e.classId).c_str(), e.seen, e.score, e.bestFrame, e.firstFrame,
                  e.lastFrame, e.firstTs, e.lastTs, path.c_str());
    csv << line;
    return path;
}

std::vector<std::string> BestCropStore::finishAll() {
    std::vector<int> ids;
    for (const auto& kv : entries_) ids.push_back(kv.first);
    std::vector<std::string> paths;
    for (int id : ids) {
        const std::string p = finish(id);
        if (!p.empty()) paths.push_back(p);
    }
    return paths;
}

bool BestCropStore::info(int id, CropInfo& out) const {
    auto it = entries_.find(id);
    if (it == entries_.end()) return false;
    const Entry& e = it->second;
    out = {e.bestFrame, e.score, e.quality, e.classId, e.seen};
    return true;
}

const cv::Mat* BestCropStore::bestCrop(int id) const {
    auto it = entries_.find(id);
    if (it == entries_.end() || it->second.crop.empty()) return nullptr;
    return &it->second.crop;
}
