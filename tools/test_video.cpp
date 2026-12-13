#include "video_source.hpp"
#include "preprocessor.hpp"
#include <iostream>

int main(int argc, char** argv) {
    int cam = (argc > 1) ? std::atoi(argv[1]) : 0;
    VideoSource src(cam);
    Frame f;

    LetterboxPreprocessor lb(640);

    if (!src.read(f)) {
        std::cout << "FAILED: could not read from camera " << cam << std::endl;
        return 1;
    }
    std::cout << "camera " << cam << ": " << f.image.cols << "x" << f.image.rows << std::endl;

    do {
        cv::Mat boxed = lb.process(f.image);
        cv::imshow("live", boxed);
        if (cv::waitKey(1) == 27) break;       // Esc quits
    } while (src.read(f));

    std::cout << "stopped after frame " << f.id << std::endl;
}