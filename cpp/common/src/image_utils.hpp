#pragma once

#include <vector>
#include <string>
#include <cstdint>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <chrono>

namespace img {

struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<uint8_t> data;

    Image() = default;
    Image(int w, int h, int c) : width(w), height(h), channels(c), data(w * h * c, 0) {}

    bool empty() const { return data.empty(); }

    uint8_t at(int x, int y, int c) const {
        return data[(y * width + x) * channels + c];
    }

    uint8_t& at(int x, int y, int c) {
        return data[(y * width + x) * channels + c];
    }
};

struct ImageF {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<float> data;

    ImageF() = default;
    ImageF(int w, int h, int c) : width(w), height(h), channels(c), data(w * h * c, 0.0f) {}

    bool empty() const { return data.empty(); }

    float at(int x, int y, int c) const {
        return data[(y * width + x) * channels + c];
    }

    float& at(int x, int y, int c) {
        return data[(y * width + x) * channels + c];
    }
};

class Timer {
public:
    Timer() : start_(std::chrono::high_resolution_clock::now()) {}

    void reset() {
        start_ = std::chrono::high_resolution_clock::now();
    }

private:
    std::chrono::high_resolution_clock::time_point start_;
};


Image resize(const Image& src, int newWidth, int newHeight);



bool fileExists(const std::string& path);

}
