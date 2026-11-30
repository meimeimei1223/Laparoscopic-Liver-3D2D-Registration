#pragma once

#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>

#include <GL/glew.h>
#include <glm/glm.hpp>

#include "mCutMesh.h"
#include "PinholeProjection.h"

#ifndef STBI_INCLUDE_STB_IMAGE_H
extern unsigned char *stbi_load(char const *filename, int *x, int *y,
                                int *channels_in_file, int desired_channels);
extern void stbi_image_free(void *retval_from_stbi_load);

extern int stbi_info(char const *filename, int *x, int *y, int *comp);
#endif
extern int stbi_write_png(const char* filename, int w, int h, int comp,
                          const void* data, int stride_in_bytes);

#include "PathConfig.h"

inline bool loadMaskPNG(const std::string& path,
                        std::vector<unsigned char>& out,
                        int& width, int& height) {
    int channels;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, 1);
    if (!data) { std::cerr << "[Mask] Cannot load " << path << std::endl; return false; }
    out.assign(data, data + (size_t)width * height);
    stbi_image_free(data);
    return true;
}

extern int gGridWidth;

inline void regenerateDepthMesh(mCutMesh* mesh, float depthScale, float meshScale,
                                int pinMode = 0,
                                const Pinhole::Intrinsics& K = Pinhole::Intrinsics{},
                                float baseScale = 0.0f) {
    if (!mesh || mesh->depthImageData.empty()) {
        std::cout << "[DepthScale] No depth data loaded" << std::endl;
        return;
    }
    int gw = gGridWidth;
    int gh = gw * mesh->loadedImageHeight / mesh->loadedImageWidth;
    int effectiveMode = (pinMode != 0 && K.valid) ? pinMode : 0;

    std::vector<float> depths;
    if (effectiveMode == 2) {

        std::string maskPath = std::string(DEPTH_OUTPUT_PATH) + "segmentation_mask.png";
        std::vector<unsigned char> maskData;
        int mW = 0, mH = 0;
        if (loadMaskPNG(maskPath, maskData, mW, mH)) {
            depths = mesh->calculateBlockDepthMetric(gw, gh, maskData, mW, mH, 0.9f);
        } else {
            std::cerr << "[DepthUtils] Mask load failed, fallback to /255 raw block" << std::endl;
            depths = mesh->calculateBlockDepthRaw(gw, gh, 0.9f);
        }
    } else {
        depths = mesh->calculateNormalizedDepth(gw, gh, 0.99f, 0.9f);
    }

    mesh->generateGridPlaneWithDepth(gw, gh, depths, 0.05f, depthScale,
                                     effectiveMode,
                                     effectiveMode ? K.fx : 0.0f,
                                     effectiveMode ? K.fy : 0.0f,
                                     effectiveMode ? K.cx : 0.0f,
                                     effectiveMode ? K.cy : 0.0f,
                                     effectiveMode ? K.width  : 0,
                                     effectiveMode ? K.height : 0,
                                     effectiveMode == 1 ? baseScale : 0.0f);
    for (size_t i = 0; i < mesh->mVertices.size(); i++)
        mesh->mVertices[i] *= meshScale;
    setUp(*mesh);
    std::cout << "[DepthScale] depthScale=" << depthScale;
    if (effectiveMode == 1) std::cout << " [DIFF PINHOLE base=" << baseScale << "]";
    else if (effectiveMode == 2) std::cout << " [PURE PINHOLE raw-depth]";
    std::cout << std::endl;
}

#include <queue>
#include <string>
#include "PathConfig.h"

struct BoundaryDistMap {
    std::vector<float> data;
    int width  = 0;
    int height = 0;
    bool valid = false;

    void invalidate() {
        valid = false;
        data.clear();
        width  = 0;
        height = 0;
    }
};

inline BoundaryDistMap g_boundaryDistMap;

inline BoundaryDistMap g_instrumentDistMap;

struct ProjectedLiverMask {
    std::vector<uint8_t> data;
    int  width  = 0;
    int  height = 0;
    bool valid  = false;

    void invalidate() { valid = false; }
};

inline ProjectedLiverMask g_projectedLiverMask;

inline void maskKeepLargestComponent(std::vector<bool>& m, int w, int h) {
    std::vector<int> label((size_t)w * h, 0);
    int nextLabel = 0;
    int bestLabel = 0;
    int bestSize  = 0;
    const int dx[] = {1, -1, 0, 0};
    const int dy[] = {0, 0, 1, -1};
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if (!m[y * w + x] || label[y * w + x] != 0) continue;
            ++nextLabel;
            int compSize = 0;
            std::queue<std::pair<int,int>> q;
            q.push({x, y});
            label[y * w + x] = nextLabel;
            while (!q.empty()) {
                auto [cx, cy] = q.front(); q.pop();
                ++compSize;
                for (int d = 0; d < 4; d++) {
                    int nx = cx + dx[d], ny = cy + dy[d];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    int ni = ny * w + nx;
                    if (!m[ni] || label[ni] != 0) continue;
                    label[ni] = nextLabel;
                    q.push({nx, ny});
                }
            }
            if (compSize > bestSize) { bestSize = compSize; bestLabel = nextLabel; }
        }
    }
    if (bestLabel == 0) return;
    int kept = 0, dropped = 0;
    for (int i = 0; i < w * h; i++) {
        if (m[i] && label[i] != bestLabel) { m[i] = false; dropped++; }
        else if (m[i]) kept++;
    }
    std::cout << "[MaskCleanup] components=" << nextLabel
              << "  kept=" << kept << "px  dropped=" << dropped << "px" << std::endl;
}

inline bool g_maskKeepLargestOnly = false;

inline bool loadMaskAndComputeBoundaryMap(const std::string& maskPath) {
    int w, h, ch;
    unsigned char* img = stbi_load(maskPath.c_str(), &w, &h, &ch, 1);
    if (!img) {
        std::cerr << "[Boundary] Failed to load mask: " << maskPath << std::endl;
        return false;
    }

    std::vector<bool> mask(w * h);
    for (int i = 0; i < w * h; i++)
        mask[i] = (img[i] > 127);
    stbi_image_free(img);

    if (g_maskKeepLargestOnly) {
        maskKeepLargestComponent(mask, w, h);
    } else {
        std::cout << "[MaskCleanup] keep-largest-component SKIPPED "
                     "(trusting the mask; instrument-severed lobes are kept)"
                  << std::endl;
    }

    std::vector<bool> isBoundary(w * h, false);
    const int dx[] = {1, -1, 0, 0};
    const int dy[] = {0, 0, 1, -1};
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if (!mask[y * w + x]) continue;
            for (int d = 0; d < 4; d++) {
                int nx = x + dx[d], ny = y + dy[d];
                if (nx < 0 || nx >= w || ny < 0 || ny >= h || !mask[ny * w + nx]) {
                    isBoundary[y * w + x] = true;
                    break;
                }
            }
        }
    }

    constexpr int   kOccRadius = 25;
    constexpr float kOccThresh = 0.85f;
    {

        std::vector<int> sat((size_t)(w + 1) * (h + 1), 0);
        for (int y = 1; y <= h; y++) {
            int rowSum = 0;
            for (int x = 1; x <= w; x++) {
                rowSum += mask[(y - 1) * w + (x - 1)] ? 1 : 0;
                sat[(size_t)y * (w + 1) + x] = sat[(size_t)(y - 1) * (w + 1) + x] + rowSum;
            }
        }
        auto rectSum = [&](int x0, int y0, int x1, int y1) -> int {

            if (x0 < 0) x0 = 0;  if (y0 < 0) y0 = 0;
            if (x1 >= w) x1 = w - 1;  if (y1 >= h) y1 = h - 1;
            if (x0 > x1 || y0 > y1) return 0;
            return  sat[(size_t)(y1 + 1) * (w + 1) + (x1 + 1)]
                   - sat[(size_t)(y0    ) * (w + 1) + (x1 + 1)]
                   - sat[(size_t)(y1 + 1) * (w + 1) + (x0    )]
                   + sat[(size_t)(y0    ) * (w + 1) + (x0    )];
        };
        int dropped = 0;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                if (!isBoundary[y * w + x]) continue;
                int x0 = x - kOccRadius, x1 = x + kOccRadius;
                int y0 = y - kOccRadius, y1 = y + kOccRadius;
                int areaPx = (std::min(x1, w - 1) - std::max(x0, 0) + 1)
                             * (std::min(y1, h - 1) - std::max(y0, 0) + 1);
                int occPx  = rectSum(x0, y0, x1, y1);
                float ratio = (areaPx > 0) ? (float)occPx / (float)areaPx : 0.0f;
                if (ratio > kOccThresh) {
                    isBoundary[y * w + x] = false;
                    dropped++;
                }
            }
        }
        std::cout << "[MaskCleanup] occupancy filter (R=" << kOccRadius
                  << "px, th=" << kOccThresh << "): dropped "
                  << dropped << " interior pseudo-boundary pixels" << std::endl;
    }

    g_boundaryDistMap.data.assign(w * h, -1.0f);
    g_boundaryDistMap.width  = w;
    g_boundaryDistMap.height = h;

    std::queue<std::pair<int,int>> q;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            if (isBoundary[y * w + x]) {
                g_boundaryDistMap.data[y * w + x] = 0.0f;
                q.push({x, y});
            }

    while (!q.empty()) {
        auto [cx, cy] = q.front(); q.pop();
        float cd = g_boundaryDistMap.data[cy * w + cx];
        for (int d = 0; d < 4; d++) {
            int nx = cx + dx[d], ny = cy + dy[d];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            if (!mask[ny * w + nx]) continue;
            int ni = ny * w + nx;
            if (g_boundaryDistMap.data[ni] < 0.0f) {
                g_boundaryDistMap.data[ni] = cd + 1.0f;
                q.push({nx, ny});
            }
        }
    }

    for (int i = 0; i < w * h; i++)
        if (g_boundaryDistMap.data[i] < 0.0f)
            g_boundaryDistMap.data[i] = 9999.0f;

    g_boundaryDistMap.valid = true;
    g_projectedLiverMask.invalidate();

    int bdCount = 0;
    for (int i = 0; i < w * h; i++)
        if (isBoundary[i]) bdCount++;
    std::cout << "[Boundary] Map computed: " << w << "x" << h
              << " boundary_pixels=" << bdCount << "  (after cleanup)" << std::endl;
    return true;
}

inline bool ensureBoundaryMap() {
    if (g_boundaryDistMap.valid) return true;
    std::string maskPath = DEPTH_OUTPUT_PATH + "segmentation_mask.png";
    return loadMaskAndComputeBoundaryMap(maskPath);
}

inline constexpr uint8_t LABEL_UNLABELED = 255;
inline constexpr int     LABEL_N_CLASS   = 8;

struct LabelMap {
    std::vector<uint8_t> data;
    int  width  = 0;
    int  height = 0;
    bool valid  = false;

    void invalidate() {
        valid = false;
        data.clear();
        width  = 0;
        height = 0;
    }
};

inline LabelMap g_targetLabelMap;

inline bool loadTargetLabelMap(const std::string& labelPath) {
    int w, h, ch;

    if (!stbi_info(labelPath.c_str(), &w, &h, &ch)) {
        std::cout << "[LabelMap] not found: " << labelPath
                  << "  (manual-label term inactive)" << std::endl;
        return false;
    }
    if (ch != 1) {
        std::cerr << "[LabelMap] REJECTED " << labelPath << ": " << ch
                  << "-channel image. label_map.png must be 8-bit greyscale"
                     " (pixel value = class id). Converting it would turn"
                     " colours into plausible-looking class ids."
                  << std::endl;
        return false;
    }
    unsigned char* img = stbi_load(labelPath.c_str(), &w, &h, &ch, 1);
    if (!img) {
        std::cerr << "[LabelMap] failed to decode " << labelPath << std::endl;
        return false;
    }
    g_targetLabelMap.data.assign(img, img + (size_t)w * h);
    stbi_image_free(img);
    g_targetLabelMap.width  = w;
    g_targetLabelMap.height = h;

    int counts[LABEL_N_CLASS] = {0};
    size_t nUnlabeled = 0, nCoerced = 0;
    for (auto& v : g_targetLabelMap.data) {
        if (v < LABEL_N_CLASS) { counts[v]++; continue; }
        if (v != LABEL_UNLABELED) nCoerced++;
        v = LABEL_UNLABELED;
        nUnlabeled++;
    }
    g_targetLabelMap.valid = true;

    std::cout << "[LabelMap] loaded " << labelPath << "  " << w << "x" << h;
    for (int c = 0; c < LABEL_N_CLASS; c++)
        if (counts[c]) std::cout << "  " << c << ":" << counts[c];
    std::cout << "  unlabeled:" << nUnlabeled;
    if (nCoerced)
        std::cout << "  [WARN " << nCoerced << " px had out-of-range ids"
                     " -> unlabeled]";
    std::cout << std::endl;
    return true;
}

inline bool ensureTargetLabelMap() {
    if (g_targetLabelMap.valid) return true;
    return loadTargetLabelMap(DEPTH_OUTPUT_PATH + "label_map.png");
}

inline uint8_t getTargetLabelForGridVertex(int vertIdx, int gridW, int gridH) {
    if (!g_targetLabelMap.valid) return LABEL_UNLABELED;
    int gx = vertIdx % (gridW + 1);
    int gy = vertIdx / (gridW + 1);
    float u = (float)gx / (float)gridW;
    float v = (float)gy / (float)gridH;
    int px = std::clamp((int)(u * g_targetLabelMap.width),  0, g_targetLabelMap.width  - 1);
    int py = std::clamp((int)(v * g_targetLabelMap.height), 0, g_targetLabelMap.height - 1);
    return g_targetLabelMap.data[(size_t)py * g_targetLabelMap.width + px];
}

inline float getBoundaryDistForGridVertex(int vertIdx, int gridW, int gridH) {
    if (!g_boundaryDistMap.valid) return 9999.0f;
    int gx = vertIdx % (gridW + 1);
    int gy = vertIdx / (gridW + 1);
    float u = (float)gx / (float)gridW;
    float v = (float)gy / (float)gridH;
    int px = std::clamp((int)(u * g_boundaryDistMap.width),  0, g_boundaryDistMap.width  - 1);
    int py = std::clamp((int)(v * g_boundaryDistMap.height), 0, g_boundaryDistMap.height - 1);
    return g_boundaryDistMap.data[py * g_boundaryDistMap.width + px];
}

