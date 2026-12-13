#pragma once
#include <opencv2/opencv.hpp>

//Base class every preprocessing step inherits from here
class Preprocessor{
public:
    virtual ~Preprocessor() = default;

    //It takes image in, return processed image out
    virtual cv::Mat process(const cv::Mat& input) = 0;
};

class ResizePreprocessor : public Preprocessor{
private:
    int width_, height_;
public:
    ResizePreprocessor(int width, int height);
    cv::Mat process(const cv::Mat& input) override;
};


class NormalizePreprocessor : public Preprocessor{
public:
    cv::Mat process(const cv::Mat& input) override;

};

class DenoisePreprocessor : public Preprocessor{
public:
    cv::Mat process(const cv::Mat& input) override;

};

class EdgePreprocessor : public Preprocessor{
public:
    cv::Mat process(const cv::Mat& input) override;
};

class LetterboxPreprocessor : public Preprocessor{
public:
    explicit LetterboxPreprocessor(int size = 640);
    cv::Mat process(const cv::Mat& input) override;

    // Needed later to map YOLO boxes back to the original image
    float scale() const { return scale_; }
    int padX() const { return padX_; }
    int padY() const { return padY_; }
private:
    int size_;
    float scale_ = 1.0f;
    int padX_ = 0, padY_ = 0;
};