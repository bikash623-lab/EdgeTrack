#pragma once
#include "frame_source.hpp"
#include "preprocessor.hpp"
#include <opencv2/core/types.hpp>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <optional>
#include <memory>
#include <thread>
#include <atomic>
#include <vector>





// Thread-safe queue with a size limit.
//  dropOldest = true (live camera): when full, throw away the oldest frame
// dropOldest = false (video file): when full, producer waits for space

template <typename T>

class FrameQueue{
private:
    std::queue<T> q_;
    std::mutex m_;
    std::condition_variable notEmpty_, notFull_;
    size_t maxSize_;
    bool dropOldest_;
    bool closed_ = false;
public:
    FrameQueue(size_t maxSize, bool dropOldest)
    : maxSize_(maxSize), dropOldest_(dropOldest){}

    bool push(T item){
        std::unique_lock<std::mutex> lock(m_);

        if(dropOldest_){
            while (q_.size() >= maxSize_) q_.pop();
        }
        else{
            notFull_.wait(lock, [&]{return q_.size() < maxSize_ || closed_;});
            if(closed_) return false;
        }
        q_.push(std::move(item));
        notEmpty_.notify_one();
        return true;
    }



    std::optional<T> pop(int timeoutMs){
        std::unique_lock<std::mutex> lock(m_);
        notEmpty_.wait_for(lock, std::chrono::milliseconds(timeoutMs), 
                        [&] {return !q_.empty() || closed_;});
    if (q_.empty()) return std::nullopt;
    T item = std::move(q_.front());
    q_.pop();
    notFull_.notify_one();
    return item;
    }

    void close(){
        {std::lock_guard<std::mutex> lock(m_); closed_ = true;}

        notEmpty_.notify_all();
        notFull_.notify_all();
    }

    bool finished(){
        std::lock_guard <std::mutex> lock(m_);
        return closed_ && q_.empty();
    }
};


struct ProcessedFrame {
    cv::Mat image;      // letterboxed, size x size, BGR
    cv::Mat original;   // the full frame as read, BGR
    long id = 0;
    double timestamp = 0;
    int origW = 0, origH = 0; // size of the full frame
    int viewW = 0, viewH = 0; // size of the part that was letterboxed (the crop, or the whole frame)
    int cropX = 0, cropY = 0; // top-left corner of that part inside the full frame
    float scale = 1.0f;
    int padX = 0, padY = 0;
    std::vector<float> tensor;      // 1x3xSxS RGB float 0..1, only

};


// Background thread: read frame -> letterbox -> queue
class CaptureRunner {
private:
    void loop();
    std::unique_ptr<FrameSource> source_;
    LetterboxPreprocessor letterbox_;
    FrameQueue<ProcessedFrame> queue_;
    cv::Rect crop_;     // empty = no crop
    bool makeTensor_;
    std::thread thread_;
    std::atomic<bool> stop_{false};

public:
    CaptureRunner(std::unique_ptr<FrameSource> source, int size, bool live,
    cv::Rect crop = cv::Rect(), bool makeTensor =  false);
    ~CaptureRunner();
    void start();
    void stop();
    std::optional<ProcessedFrame> get(int timeoutMs);
    bool finished() {return queue_.finished();}
};