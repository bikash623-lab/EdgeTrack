#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "frame_ref.hpp"
#include "tracker.hpp"      // TrackedBox

// Makes the picture the web page shows: cuts out the area the model sees, shrinks it to
// outWidth pixels, draws a labeled box around every tracked object and encodes it as a JPEG.
//
//   region    x1, y1, x2, y2 of the area to show, in full-frame pixels (all zeros = whole frame)
//   outWidth  width of the picture in pixels (never enlarged; 0 = keep the size)
//   quality   JPEG quality 1..100
//
// Box label:  "<id> <class name> <score in %>", for example "12 car 87%".
// The Python version in python/annotate.py does exactly the same with the same OpenCV calls.
std::vector<uint8_t> annotateJpeg(const FrameRef& frame, const std::vector<TrackedBox>& tracks,
                                  const std::vector<std::string>& classNames,
                                  const std::array<int, 4>& region, int outWidth, int quality);
