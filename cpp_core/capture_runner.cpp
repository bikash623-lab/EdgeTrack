#include "capture_runner.hpp"

CaptureRunner::CaptureRunner(std::unique_ptr<FrameSource> source, int size, bool live):
    // Live camera: hold only the newest frame, so we never run the models on an old one.
    // Video file: a small buffer, and the producer waits, so no frame is lost.
    source_(std::move(source)), letterbox_(size), queue_(live ? 1 : 4, live) {};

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
        ProcessedFrame p;
        p.image = letterbox_.process(f.image);
        p.id = f.id;
        p.timestamp = f.timestamp;
        p.origW = f.image.cols;
        p.origH = f.image.rows;
        p.scale = letterbox_.scale();
        p.padX = letterbox_.padX();
        p.padY = letterbox_.padY();
        if(!queue_.push(std::move(p))) break;
    }
    queue_.close();
}