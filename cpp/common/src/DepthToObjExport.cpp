#include "DepthToObjExport.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>

namespace depthexport {

static std::string join(const std::string& dir, const std::string& f) {
    if (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) return dir + f;
    return dir + "/" + f;
}

static std::vector<uint8_t> dilateMaskLocal(const std::vector<uint8_t>& mask,
                                            int width, int height, int radius) {
    if (radius <= 0) return mask;
    std::vector<uint8_t> tmp(mask.size(), 0), out(mask.size(), 0);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            uint8_t v = 0;
            int x0 = std::max(0, x - radius), x1 = std::min(width - 1, x + radius);
            for (int xx = x0; xx <= x1; ++xx)
                if (mask[y * width + xx]) { v = 255; break; }
            tmp[y * width + x] = v;
        }
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            uint8_t v = 0;
            int y0 = std::max(0, y - radius), y1 = std::min(height - 1, y + radius);
            for (int yy = y0; yy <= y1; ++yy)
                if (tmp[yy * width + x]) { v = 255; break; }
            out[y * width + x] = v;
        }
    return out;
}

bool loadDepthMetricBin(const std::string& path, DepthBin& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    uint32_t magic = 0, w = 0, h = 0, reserved = 0;
    ifs.read(reinterpret_cast<char*>(&magic), 4);
    ifs.read(reinterpret_cast<char*>(&w), 4);
    ifs.read(reinterpret_cast<char*>(&h), 4);
    ifs.read(reinterpret_cast<char*>(&reserved), 4);
    if (!ifs || magic != 0x44455054u) {
        std::cerr << "[DepthExport] bad depth_metric.bin header: " << path << std::endl;
        return false;
    }
    if (w == 0 || h == 0 || w > 100000u || h > 100000u) return false;
    out.width  = (int)w;
    out.height = (int)h;
    out.depth.resize((size_t)w * h);
    ifs.read(reinterpret_cast<char*>(out.depth.data()),
             (std::streamsize)(out.depth.size() * sizeof(float)));
    return (bool)ifs && out.valid();
}

}
