#include "capture_runner.hpp"
#include "preprocess_cpu.hpp"
#include <opencv2/core/types.hpp>

CaptureRunner::CaptureRunner(std::unique_ptr<FrameSource> source, int size, bool live, cv::Rect crop, bool makeTensor):
    // Live camera: hold only the newest frame, so we never run the models on an old one.
    // Video file: a small buffer, and the producer waits, so no frame is lost.
    source_(std::move(source)), letterbox_(size), queue_(live ? 1 : 4, live), crop_(crop), makeTensor_(makeTensor) {};

CaptureRunner::~CaptureRunner() {stop();}


void CaptureRunner::start(){
    if (thread_.joinable()) return; // already started (or stopped but not restartable)
    thread_ = std::thread(&CaptureRunner::loop, this);
}

void CaptureRunner::stop(){
    stop_ = true;
    queue_.close();
    if(thread_.joinable()) thread_.join();
}


std::optional<ProcessedFrame> CaptureRunner::get(int timeoutMs){
    return queue_.pop(timeoutMs);
}

void CaptureRunner::loop(){
    Frame f;
    while(!stop_ && source_ ->read(f)){
        // // Which part of the frame goes to the model? The whole frame if no crop was given.
        cv::Rect frameRect(0, 0, f.image.cols, f.image.rows);
        cv::Rect roi = (crop_.area() > 0) ? (crop_ & frameRect) : frameRect;
        if (roi.area() == 0) roi = frameRect;    //crop is outside the picture: use the full frame
        cv::Mat view = f.image(roi);        // // a window into the same pixels, no copy


        ProcessedFrame p;
        p.image = letterbox_.process(view);
        if (makeTensor_) {
            p.tensor.resize((size_t)3 * p.image.rows * p.image.cols);
            bgrToTensor(p.image, p.tensor.data());
        }
        p.original = f.image;       // shares the buffer, no copy
        p.id = f.id;
        p.timestamp = f.timestamp;
        p.origW = f.image.cols;
        p.origH = f.image.rows;
        p.viewW = roi.width;
        p.viewH = roi.height;
        p.cropX = roi.x;
        p.cropY = roi.y;
        p.scale = letterbox_.scale();
        p.padX = letterbox_.padX();
        p.padY = letterbox_.padY();
        if(!queue_.push(std::move(p))) break;

    }
    queue_.close();
}