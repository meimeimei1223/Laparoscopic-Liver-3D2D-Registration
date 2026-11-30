#ifndef MCUTMESH_H
#define MCUTMESH_H
#include <GL/glew.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include "PlatformCompat.h"

#ifndef STBI_INCLUDE_STB_IMAGE_H
extern unsigned char *stbi_load(char const *filename, int *x, int *y, int *channels_in_file, int desired_channels);
extern void stbi_image_free(void *retval_from_stbi_load);
#endif
struct mCutMesh {
    GLuint VAO = 0, VBO = 0, EBO = 0, NBO = 0, TBO = 0, textureID = 0;
    std::vector<GLfloat> mVertices;
    std::vector<GLfloat> mNormals;
    std::vector<GLfloat> mTexCoords;
    std::vector<GLuint> mIndices;
    int numFaces;
    glm::vec3 mColor;
    bool hasTexture = false;
    std::vector<unsigned char> loadedImageData;
    int loadedImageWidth = 0;
    int loadedImageHeight = 0;
    int loadedImageChannels = 0;
    std::vector<float> depthImageData;
    int depthWidth = 0;
    int depthHeight = 0;
    bool useLiveCamera = false;

    bool exportStlFile(const std::string& filepath) const {
        std::ofstream file(filepath, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error: Could not create STL file " << filepath << std::endl;
            return false;
        }
        const size_t numTris = mIndices.size() / 3;
        char header[80] = {0};
        std::snprintf(header, sizeof(header), "Binary STL exported from mCutMesh");
        file.write(header, 80);

        uint32_t triCount = static_cast<uint32_t>(numTris);
        file.write(reinterpret_cast<const char*>(&triCount), 4);

        const uint16_t attrZero = 0;
        for (size_t i = 0; i + 2 < mIndices.size(); i += 3) {
            GLuint i0 = mIndices[i], i1 = mIndices[i+1], i2 = mIndices[i+2];
            if ((size_t)i0 * 3 + 2 >= mVertices.size() ||
                (size_t)i1 * 3 + 2 >= mVertices.size() ||
                (size_t)i2 * 3 + 2 >= mVertices.size()) continue;
            float v0[3] = { mVertices[3*i0], mVertices[3*i0+1], mVertices[3*i0+2] };
            float v1[3] = { mVertices[3*i1], mVertices[3*i1+1], mVertices[3*i1+2] };
            float v2[3] = { mVertices[3*i2], mVertices[3*i2+1], mVertices[3*i2+2] };

            float ax = v1[0]-v0[0], ay = v1[1]-v0[1], az = v1[2]-v0[2];
            float bx = v2[0]-v0[0], by = v2[1]-v0[1], bz = v2[2]-v0[2];
            float nx = ay*bz - az*by;
            float ny = az*bx - ax*bz;
            float nz = ax*by - ay*bx;
            float len = std::sqrt(nx*nx + ny*ny + nz*nz);
            if (len > 1e-12f) { nx/=len; ny/=len; nz/=len; }
            else              { nx = 0.0f; ny = 0.0f; nz = 0.0f; }
            float n[3] = { nx, ny, nz };
            file.write(reinterpret_cast<const char*>(n),  12);
            file.write(reinterpret_cast<const char*>(v0), 12);
            file.write(reinterpret_cast<const char*>(v1), 12);
            file.write(reinterpret_cast<const char*>(v2), 12);
            file.write(reinterpret_cast<const char*>(&attrZero), 2);
        }
        file.close();
        std::cout << "Successfully exported STL file: " << filepath
                  << "  (triangles=" << numTris << ")" << std::endl;
        return true;
    }
    void generateCubeTexCoords() {
        mTexCoords.clear();
        if (mVertices.size() == 24 * 3) {
            std::vector<glm::vec2> faceUVs = {
                {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}
            };
            for (int face = 0; face < 6; face++) {
                for (const auto& uv : faceUVs) {
                    mTexCoords.push_back(uv.x);
                    mTexCoords.push_back(uv.y);
                }
            }
        } else {
            for (size_t i = 0; i < mVertices.size(); i += 3) {
                float x = mVertices[i];
                float y = mVertices[i + 1];
                float z = mVertices[i + 2];
                float u = 0.5f + atan2(z, x) / (2.0f * M_PI);
                float v = 0.5f + asin(y) / M_PI;
                mTexCoords.push_back(u);
                mTexCoords.push_back(v);
            }
        }
    }
    void cleanup() {
        glDeleteVertexArrays(1, &VAO);
        glDeleteBuffers(1, &VBO);
        glDeleteBuffers(1, &NBO);
        glDeleteBuffers(1, &EBO);
        glDeleteBuffers(1, &TBO);
        if (hasTexture) {
            glDeleteTextures(1, &textureID);
        }
    }
    mCutMesh loadMeshFromFile(const char* filePath) {
        mCutMesh mesh;
        std::ifstream file(filePath);
        if (!file.is_open()) {
            std::cerr << "Error: Could not open file " << filePath << std::endl;
            return mesh;
        }
        std::vector<glm::vec3> vertices;
        std::vector<glm::vec2> texCoords;
        std::vector<std::vector<int>> faces;
        std::vector<std::vector<int>> texIndices;
        std::string line;
        while (std::getline(file, line)) {
            std::istringstream iss(line);
            std::string type;
            iss >> type;
            if (type == "v") {
                float x, y, z;
                iss >> x >> y >> z;
                vertices.push_back(glm::vec3(x, y, z));
            }
            else if (type == "vt") {
                float u, v;
                iss >> u >> v;
                texCoords.push_back(glm::vec2(u, v));
            }
            else if (type == "f") {
                std::vector<int> face;
                std::vector<int> texFace;
                std::string vertex;
                while (iss >> vertex) {
                    size_t pos1 = vertex.find('/');
                    size_t pos2 = vertex.find('/', pos1 + 1);
                    std::string vIdx = vertex.substr(0, pos1);
                    face.push_back(std::stoi(vIdx) - 1);
                    if (pos1 != std::string::npos && pos2 != std::string::npos) {
                        std::string vtIdx = vertex.substr(pos1 + 1, pos2 - pos1 - 1);
                        if (!vtIdx.empty()) {
                            texFace.push_back(std::stoi(vtIdx) - 1);
                        }
                    }
                }
                if (face.size() >= 3) {
                    for (size_t i = 1; i < face.size() - 1; ++i) {
                        std::vector<int> triangle = {face[0], face[i], face[i + 1]};
                        faces.push_back(triangle);
                        if (!texFace.empty() && texFace.size() == face.size()) {
                            std::vector<int> texTriangle = {texFace[0], texFace[i], texFace[i + 1]};
                            texIndices.push_back(texTriangle);
                        }
                    }
                }
            }
        }
        file.close();
        mesh.mVertices.clear();
        mesh.mVertices.reserve(vertices.size() * 3);
        for (const auto& vertex : vertices) {
            mesh.mVertices.push_back(vertex.x);
            mesh.mVertices.push_back(vertex.y);
            mesh.mVertices.push_back(vertex.z);
        }
        mesh.mIndices.clear();
        mesh.mIndices.reserve(faces.size() * 3);
        for (const auto& face : faces) {
            for (int idx : face) {
                mesh.mIndices.push_back(static_cast<GLuint>(idx));
            }
        }
        if (texCoords.empty() || texIndices.empty()) {
            mesh.generateCubeTexCoords();
        } else {
            mesh.mTexCoords.clear();
            mesh.mTexCoords.reserve(vertices.size() * 2);
            for (size_t i = 0; i < vertices.size(); i++) {
                if (i < texCoords.size()) {
                    mesh.mTexCoords.push_back(texCoords[i].x);
                    mesh.mTexCoords.push_back(texCoords[i].y);
                } else {
                    mesh.mTexCoords.push_back(0.0f);
                    mesh.mTexCoords.push_back(0.0f);
                }
            }
        }
        mesh.numFaces = faces.size();
        mesh.mColor = glm::vec3(0.7f, 0.7f, 0.7f);

        std::cout << "[MeshLoad] " << filePath
                  << "  V:" << vertices.size()
                  << " F:" << faces.size() << std::endl;
        return mesh;
    }
    std::vector<float> applyGaussianSmoothing(const std::vector<float>& depths,
                                              int gridWidth, int gridHeight,
                                              int iterations = 2) {
        std::vector<float> smoothed = depths;
        std::vector<float> temp(depths.size());
        float kernel[3][3] = {
            {0.0625f, 0.125f, 0.0625f},
            {0.125f,  0.25f,  0.125f},
            {0.0625f, 0.125f, 0.0625f}
        };
        for (int iter = 0; iter < iterations; iter++) {
            for (int y = 0; y <= gridHeight; y++) {
                for (int x = 0; x <= gridWidth; x++) {
                    int idx = y * (gridWidth + 1) + x;
                    float sum = 0.0f;
                    float weightSum = 0.0f;
                    for (int ky = -1; ky <= 1; ky++) {
                        for (int kx = -1; kx <= 1; kx++) {
                            int ny = y + ky;
                            int nx = x + kx;
                            if (ny >= 0 && ny <= gridHeight &&
                                nx >= 0 && nx <= gridWidth) {
                                int nidx = ny * (gridWidth + 1) + nx;
                                float weight = kernel[ky + 1][kx + 1];
                                sum += smoothed[nidx] * weight;
                                weightSum += weight;
                            }
                        }
                    }
                    temp[idx] = sum / weightSum;
                }
            }
            smoothed = temp;
        }
        return smoothed;
    }
    std::vector<float> applyEdgeMask(const std::vector<float>& depths,
                                     int gridWidth, int gridHeight,
                                     float centerRatio = 0.9f) {
        std::vector<float> masked = depths;
        float centerWidth = gridWidth * centerRatio / 2.0f;
        float centerHeight = gridHeight * centerRatio / 2.0f;
        float centerX = gridWidth / 2.0f;
        float centerY = gridHeight / 2.0f;
        std::cout << "Masking edges: keeping center "
                  << (centerRatio * 100) << "% region" << std::endl;
        int maskedCount = 0;
        for (int y = 0; y <= gridHeight; y++) {
            for (int x = 0; x <= gridWidth; x++) {
                int idx = y * (gridWidth + 1) + x;
                float dx = std::abs(x - centerX);
                float dy = std::abs(y - centerY);
                if (dx > centerWidth || dy > centerHeight) {
                    masked[idx] = 0.0f;
                    maskedCount++;
                }
            }
        }
        std::cout << "Masked " << maskedCount << " edge vertices (set to flat)" << std::endl;
        return masked;
    }
    std::vector<float> calculateNormalizedDepth(int gridWidth, int gridHeight,
                                                float percentile = 0.95f,
                                                float maskRatio = 0.9f) {
        if (depthImageData.empty()) {
            std::cerr << "Error: No depth image loaded" << std::endl;
            return std::vector<float>();
        }
        int imgWidth = depthWidth;
        int imgHeight = depthHeight;
        float blockWidthF  = (float)imgWidth  / gridWidth;
        float blockHeightF = (float)imgHeight / gridHeight;
        int halfBlockW = std::max(1, (int)(blockWidthF  / 2.0f));
        int halfBlockH = std::max(1, (int)(blockHeightF / 2.0f));
        std::cout << "Block size: " << blockWidthF << "x" << blockHeightF
                  << " pixels (float)" << std::endl;
        std::vector<float> rawDepths;
        rawDepths.reserve((gridWidth + 1) * (gridHeight + 1));
        for (int gy = 0; gy <= gridHeight; gy++) {
            for (int gx = 0; gx <= gridWidth; gx++) {
                int centerX = (int)((float)gx / gridWidth  * (imgWidth  - 1));
                int centerY = (int)((float)gy / gridHeight * (imgHeight - 1));
                int startX = std::max(0, centerX - halfBlockW);
                int endX   = std::min(imgWidth,  centerX + halfBlockW + 1);
                int startY = std::max(0, centerY - halfBlockH);
                int endY   = std::min(imgHeight, centerY + halfBlockH + 1);
                float sum = 0.0f;
                int count = 0;
                for (int y = startY; y < endY; y++) {
                    for (int x = startX; x < endX; x++) {
                        float val = depthImageData[y * depthWidth + x];
                        if (val > 0.0f) {
                            sum += val;
                            count++;
                        }
                    }
                }
                float avgDepth = (count > 0) ? (sum / count) : 0.0f;
                rawDepths.push_back(avgDepth);
            }
        }
        std::vector<float> sortedDepths = rawDepths;
        std::sort(sortedDepths.begin(), sortedDepths.end());
        int percentileIndex = static_cast<int>(sortedDepths.size() * percentile);
        float maxDepth = sortedDepths[percentileIndex];

        float minDepth = 0.0f;
        for (float d : sortedDepths) {
            if (d > 0.0f) { minDepth = d; break; }
        }
        std::cout << "Raw depth range: " << minDepth << " - " << maxDepth
                  << " (95th percentile, excluding mask)" << std::endl;
        std::vector<float> normalizedDepths;
        normalizedDepths.reserve(rawDepths.size());
        float depthRange = maxDepth - minDepth;
        if (depthRange < 1.0f) {
            std::cerr << "Warning: Depth range too small" << std::endl;
            return std::vector<float>(rawDepths.size(), 0.0f);
        }
        for (float depth : rawDepths) {
            if (depth <= 0.0f) {
                normalizedDepths.push_back(0.0f);
            } else {
                float normalized = (depth - minDepth) / depthRange;
                normalized = std::max(0.0f, std::min(1.0f, normalized));
                normalizedDepths.push_back(normalized);
            }
        }
        std::cout << "Normalized " << normalizedDepths.size() << " depth values" << std::endl;
        if (maskRatio < 1.0f) {
            normalizedDepths = applyEdgeMask(normalizedDepths, gridWidth, gridHeight, maskRatio);
        }
        std::cout << "Applying Gaussian smoothing (5x5)..." << std::endl;
        normalizedDepths = applyGaussianSmoothing(normalizedDepths, gridWidth, gridHeight, 2);
        std::cout << "Smoothing complete" << std::endl;
        return normalizedDepths;
    }
    std::vector<float> calculateBlockDepthRaw(int gridWidth, int gridHeight, float maskRatio = 0.9f) {
        if (depthImageData.empty()) {
            std::cerr << "Error: No depth image loaded" << std::endl;
            return std::vector<float>();
        }
        int imgWidth = depthWidth;
        int imgHeight = depthHeight;
        float blockWidthF  = (float)imgWidth  / gridWidth;
        float blockHeightF = (float)imgHeight / gridHeight;
        int halfBlockW = std::max(1, (int)(blockWidthF  / 2.0f));
        int halfBlockH = std::max(1, (int)(blockHeightF / 2.0f));
        std::cout << "[RawDepth] Block size: " << blockWidthF << "x" << blockHeightF
                  << " pixels (float)" << std::endl;
        std::vector<float> rawDepths;
        rawDepths.reserve((gridWidth + 1) * (gridHeight + 1));
        for (int gy = 0; gy <= gridHeight; gy++) {
            for (int gx = 0; gx <= gridWidth; gx++) {
                int centerX = (int)((float)gx / gridWidth  * (imgWidth  - 1));
                int centerY = (int)((float)gy / gridHeight * (imgHeight - 1));
                int startX = std::max(0, centerX - halfBlockW);
                int endX   = std::min(imgWidth,  centerX + halfBlockW + 1);
                int startY = std::max(0, centerY - halfBlockH);
                int endY   = std::min(imgHeight, centerY + halfBlockH + 1);
                float sum = 0.0f;
                int count = 0;
                for (int y = startY; y < endY; y++) {
                    for (int x = startX; x < endX; x++) {
                        float val = depthImageData[y * depthWidth + x];
                        if (val > 0.0f) {
                            sum += val;
                            count++;
                        }
                    }
                }
                float avgDepth = (count > 0) ? (sum / count) : 0.0f;
                rawDepths.push_back(avgDepth);
            }
        }
        float minVal = 1e30f, maxVal = -1e30f;
        for (size_t k = 0; k < rawDepths.size(); ++k) {
            if (rawDepths[k] > 0.0f) {
                rawDepths[k] /= 255.0f;
                if (rawDepths[k] < minVal) minVal = rawDepths[k];
                if (rawDepths[k] > maxVal) maxVal = rawDepths[k];
            }
        }
        int nNonZero = 0;
        for (float d : rawDepths) if (d > 0.0f) nNonZero++;
        std::cout << "[RawDepth] Range: [" << minVal << ", " << maxVal
                  << "] nonZero=" << nNonZero << "/" << rawDepths.size()
                  << " (scaled to /255, no min-max renorm)" << std::endl;
        size_t ctrIdx = rawDepths.size() / 2;
        std::cout << "[RawDepth] samples: first=" << rawDepths[0]
                  << " center=" << rawDepths[ctrIdx]
                  << " last=" << rawDepths.back() << std::endl;
        if (maskRatio < 1.0f) {
            rawDepths = applyEdgeMask(rawDepths, gridWidth, gridHeight, maskRatio);
        }
        std::cout << "[RawDepth] Applying Gaussian smoothing (5x5)..." << std::endl;
        rawDepths = applyGaussianSmoothing(rawDepths, gridWidth, gridHeight, 2);
        return rawDepths;
    }
    std::vector<float> calculateBlockDepthMetric(int gridWidth, int gridHeight,
                                                 const std::vector<unsigned char>& maskData,
                                                 int maskWidth, int maskHeight,
                                                 float maskRatio = 0.9f) {
        if (depthImageData.empty()) {
            std::cerr << "[MetricBlock] No depth data loaded" << std::endl;
            return std::vector<float>();
        }
        if ((int)maskData.size() != maskWidth * maskHeight) {
            std::cerr << "[MetricBlock] Mask size mismatch" << std::endl;
            return std::vector<float>();
        }
        int imgW = depthWidth, imgH = depthHeight;
        float blockWF = (float)imgW / gridWidth;
        float blockHF = (float)imgH / gridHeight;
        int halfW = std::max(1, (int)(blockWF / 2.0f));
        int halfH = std::max(1, (int)(blockHF / 2.0f));

        std::cout << "[MetricBlock] grid=" << (gridWidth+1) << "x" << (gridHeight+1)
                  << " block=" << blockWF << "x" << blockHF << std::endl;

        std::vector<float> rawDepths;
        rawDepths.reserve((gridWidth + 1) * (gridHeight + 1));
        for (int gy = 0; gy <= gridHeight; ++gy) {
            for (int gx = 0; gx <= gridWidth; ++gx) {
                int cx = (int)((float)gx / gridWidth  * (imgW - 1));
                int cy = (int)((float)gy / gridHeight * (imgH - 1));
                int x0 = std::max(0, cx - halfW), x1 = std::min(imgW, cx + halfW + 1);
                int y0 = std::max(0, cy - halfH), y1 = std::min(imgH, cy + halfH + 1);

                float sum = 0.0f;
                int count = 0;
                for (int y = y0; y < y1; ++y) {
                    for (int x = x0; x < x1; ++x) {

                        int mx = std::min(maskWidth  - 1, (int)((float)x * maskWidth  / imgW));
                        int my = std::min(maskHeight - 1, (int)((float)y * maskHeight / imgH));
                        if (maskData[my * maskWidth + mx] > 127) {
                            float v = depthImageData[y * imgW + x];
                            if (v > 0.0f) { sum += v; count++; }
                        }
                    }
                }
                rawDepths.push_back(count > 0 ? sum / count : 0.0f);
            }
        }

        float dmin = 1e30f, dmax = -1e30f;
        int nz = 0;
        for (float d : rawDepths) {
            if (d > 0.0f) {
                if (d < dmin) dmin = d; if (d > dmax) dmax = d; nz++;
            }
        }
        std::cout << "[MetricBlock] Range=[" << dmin << ", " << dmax
                  << "] m, nonZero=" << nz << "/" << rawDepths.size() << std::endl;

        if (dmax > 0.0f) {
            for (auto& d : rawDepths) {
                if (d > 0.0f) {
                    d = dmax - d;
                }

            }
            float invMin = 1e30f, invMax = -1e30f;
            for (float d : rawDepths) {
                if (d > 0.0f) {
                    if (d < invMin) invMin = d;
                    if (d > invMax) invMax = d;
                }
            }
            std::cout << "[MetricBlock] After inversion range=[" << invMin << ", " << invMax
                      << "] (larger = closer to camera)" << std::endl;
        }

        if (maskRatio < 1.0f) {
            rawDepths = applyEdgeMask(rawDepths, gridWidth, gridHeight, maskRatio);
        }
        rawDepths = applyGaussianSmoothing(rawDepths, gridWidth, gridHeight, 2);
        return rawDepths;
    }
    std::vector<float> calculateNormalizedDepth(int gridWidth, int gridHeight, float percentile = 0.95f) {
        if (depthImageData.empty()) {
            std::cerr << "Error: No depth image loaded" << std::endl;
            return std::vector<float>();
        }
        int imgWidth = depthWidth;
        int imgHeight = depthHeight;
        float blockWidthF  = (float)imgWidth  / gridWidth;
        float blockHeightF = (float)imgHeight / gridHeight;
        int halfBlockW = std::max(1, (int)(blockWidthF  / 2.0f));
        int halfBlockH = std::max(1, (int)(blockHeightF / 2.0f));
        std::cout << "Block size: " << blockWidthF << "x" << blockHeightF
                  << " pixels (float)" << std::endl;
        std::vector<float> rawDepths;
        rawDepths.reserve((gridWidth + 1) * (gridHeight + 1));
        for (int gy = 0; gy <= gridHeight; gy++) {
            for (int gx = 0; gx <= gridWidth; gx++) {
                int centerX = (int)((float)gx / gridWidth  * (imgWidth  - 1));
                int centerY = (int)((float)gy / gridHeight * (imgHeight - 1));
                int startX = std::max(0, centerX - halfBlockW);
                int endX   = std::min(imgWidth,  centerX + halfBlockW + 1);
                int startY = std::max(0, centerY - halfBlockH);
                int endY   = std::min(imgHeight, centerY + halfBlockH + 1);
                float sum = 0.0f;
                int count = 0;
                for (int y = startY; y < endY; y++) {
                    for (int x = startX; x < endX; x++) {
                        float val = depthImageData[y * depthWidth + x];
                        if (val > 0.0f) {
                            sum += val;
                            count++;
                        }
                    }
                }
                float avgDepth = (count > 0) ? (sum / count) : 0.0f;
                rawDepths.push_back(avgDepth);
            }
        }
        std::vector<float> sortedDepths = rawDepths;
        std::sort(sortedDepths.begin(), sortedDepths.end());
        int percentileIndex = static_cast<int>(sortedDepths.size() * percentile);
        float maxDepth = sortedDepths[percentileIndex];
        float minDepth = 0.0f;
        for (float d : sortedDepths) {
            if (d > 0.0f) { minDepth = d; break; }
        }
        std::cout << "Raw depth range: " << minDepth << " - " << maxDepth
                  << " (95th percentile, excluding mask)" << std::endl;
        std::vector<float> normalizedDepths;
        normalizedDepths.reserve(rawDepths.size());
        float depthRange = maxDepth - minDepth;
        if (depthRange < 1.0f) {
            std::cerr << "Warning: Depth range too small, using raw values" << std::endl;
            return std::vector<float>(rawDepths.size(), 0.0f);
        }
        for (float depth : rawDepths) {
            if (depth <= 0.0f) {
                normalizedDepths.push_back(0.0f);
            } else {
                float normalized = (depth - minDepth) / depthRange;
                normalized = std::max(0.0f, std::min(1.0f, normalized));
                normalizedDepths.push_back(normalized);
            }
        }
        std::cout << "Normalized " << normalizedDepths.size() << " depth values" << std::endl;
        std::cout << "Applying Gaussian smoothing..." << std::endl;
        normalizedDepths = applyGaussianSmoothing(normalizedDepths, gridWidth, gridHeight, 3);
        std::cout << "Smoothing complete" << std::endl;
        return normalizedDepths;
    }
    void recalculateFrontNormals(int gridWidth, int gridHeight) {
        int frontVertexCount = (gridWidth + 1) * (gridHeight + 1);
        std::cout << "Recalculating normals for " << frontVertexCount << " front vertices..." << std::endl;
        for (int i = 0; i < frontVertexCount * 3; i++) {
            mNormals[i] = 0.0f;
        }
        for (int y = 0; y < gridHeight; y++) {
            for (int x = 0; x < gridWidth; x++) {
                GLuint topLeft = y * (gridWidth + 1) + x;
                GLuint topRight = topLeft + 1;
                GLuint bottomLeft = (y + 1) * (gridWidth + 1) + x;
                GLuint bottomRight = bottomLeft + 1;
                glm::vec3 vTL(mVertices[topLeft*3], mVertices[topLeft*3+1], mVertices[topLeft*3+2]);
                glm::vec3 vTR(mVertices[topRight*3], mVertices[topRight*3+1], mVertices[topRight*3+2]);
                glm::vec3 vBL(mVertices[bottomLeft*3], mVertices[bottomLeft*3+1], mVertices[bottomLeft*3+2]);
                glm::vec3 vBR(mVertices[bottomRight*3], mVertices[bottomRight*3+1], mVertices[bottomRight*3+2]);
                glm::vec3 edge1_1 = vBL - vTL;
                glm::vec3 edge2_1 = vTR - vTL;
                glm::vec3 normal1 = glm::normalize(glm::cross(edge1_1, edge2_1));
                glm::vec3 edge1_2 = vBL - vTR;
                glm::vec3 edge2_2 = vBR - vTR;
                glm::vec3 normal2 = glm::normalize(glm::cross(edge1_2, edge2_2));
                mNormals[topLeft*3] += normal1.x;
                mNormals[topLeft*3+1] += normal1.y;
                mNormals[topLeft*3+2] += normal1.z;
                mNormals[bottomLeft*3] += normal1.x;
                mNormals[bottomLeft*3+1] += normal1.y;
                mNormals[bottomLeft*3+2] += normal1.z;
                mNormals[topRight*3] += normal1.x;
                mNormals[topRight*3+1] += normal1.y;
                mNormals[topRight*3+2] += normal1.z;
                mNormals[topRight*3] += normal2.x;
                mNormals[topRight*3+1] += normal2.y;
                mNormals[topRight*3+2] += normal2.z;
                mNormals[bottomLeft*3] += normal2.x;
                mNormals[bottomLeft*3+1] += normal2.y;
                mNormals[bottomLeft*3+2] += normal2.z;
                mNormals[bottomRight*3] += normal2.x;
                mNormals[bottomRight*3+1] += normal2.y;
                mNormals[bottomRight*3+2] += normal2.z;
            }
        }
        for (int i = 0; i < frontVertexCount; i++) {
            glm::vec3 n(mNormals[i*3], mNormals[i*3+1], mNormals[i*3+2]);
            float length = glm::length(n);
            if (length > 0.0001f) {
                n /= length;
            } else {
                n = glm::vec3(0.0f, 0.0f, 1.0f);
            }
            mNormals[i*3] = n.x;
            mNormals[i*3+1] = n.y;
            mNormals[i*3+2] = n.z;
        }
        std::cout << "Normals recalculated." << std::endl;
    }
    void generateGridPlaneWithDepth(int gridWidth, int gridHeight,
                                    const std::vector<float>& normalizedDepths,
                                    float thickness = 0.05f,
                                    float depthScale = 1.0f,
                                    int   pinMode = 0,
                                    float fx = 0.0f, float fy = 0.0f,
                                    float cx = 0.0f, float cy = 0.0f,
                                    int   imgW = 0, int imgH = 0,
                                    float baseScale = 0.0f) {
        mVertices.clear();
        mNormals.clear();
        mTexCoords.clear();
        mIndices.clear();
        float planeWidth = (loadedImageWidth > 0 && loadedImageHeight > 0)
                               ? (float)loadedImageWidth / (float)loadedImageHeight
                               : (float)gridWidth / gridHeight;
        float planeHeight = 1.0f;
        float halfThickness = thickness / 2.0f;
        int expectedSize = (gridWidth + 1) * (gridHeight + 1);
        if (normalizedDepths.size() != expectedSize) {
            std::cerr << "Error: Depth data size mismatch. Expected " << expectedSize
                      << ", got " << normalizedDepths.size() << std::endl;
            return;
        }
        bool validK = (fx > 0.0f && fy > 0.0f && imgW > 0 && imgH > 0);
        bool useDiff = (pinMode == 1) && validK;
        bool usePure = (pinMode == 2) && validK;
        float pureScale = usePure ? (planeWidth * fx / (float)imgW) : 1.0f;
        float deltaScale = depthScale - baseScale;
        std::cout << "Generating depth grid: " << (gridWidth+1) << "x" << (gridHeight+1)
                  << " vertices, depth scale=" << depthScale;
        if (useDiff) std::cout << " [DIFF PINHOLE base=" << baseScale << " delta=" << deltaScale << "]";
        else if (usePure) std::cout << " [PURE PINHOLE sK=" << pureScale << "]";
        std::cout << std::endl;
        if (usePure) {
            std::cout << "[GenDBG] usePure=true, halfThk IGNORED (scale invariance)" << std::endl;
            std::cout << "[GenDBG] planeWidth=" << planeWidth << " fx=" << fx
                      << " cx=" << cx << " pureScale=" << pureScale << std::endl;
            if (!normalizedDepths.empty()) {
                float dmin = 1e30f, dmax = -1e30f;
                for (float d : normalizedDepths) {
                    if (d > 0.0f) { if (d < dmin) dmin = d; if (d > dmax) dmax = d; }
                }
                std::cout << "[GenDBG] input depth range: [" << dmin << ", " << dmax << "]" << std::endl;
                std::cout << "[GenDBG] expected Z range: [" << dmin*depthScale << ", " << dmax*depthScale << "]" << std::endl;
                std::cout << "[GenDBG] expected X range at image edge (u=1, d=" << dmin << "): "
                          << (float)imgW * 0.5f * dmin * depthScale / fx * pureScale << std::endl;
            }
        }

        int depthIndex = 0;
        for (int y = 0; y <= gridHeight; y++) {
            for (int x = 0; x <= gridWidth; x++) {
                float u = (float)x / gridWidth;
                float v = (float)y / gridHeight;
                float depth = normalizedDepths[depthIndex++];
                float posZ = halfThickness + depth * depthScale;
                float posX, posY;
                if (useDiff) {
                    float px = u * (float)imgW;
                    float py = v * (float)imgH;
                    float ZDelta = depth * deltaScale;
                    posX = (u - 0.5f) * planeWidth  + (px - cx) * ZDelta / fx;
                    posY = (0.5f - v) * planeHeight - (py - cy) * ZDelta / fy;
                } else if (usePure) {
                    float px = u * (float)imgW;
                    float py = v * (float)imgH;
                    float Zpure = depth * depthScale;
                    if (Zpure < 1e-6f) Zpure = 1e-6f;
                    posX =  (px - cx) * Zpure / fx * pureScale;
                    posY = -(py - cy) * Zpure / fy * pureScale;
                    posZ = Zpure;
                } else {
                    posX = (u - 0.5f) * planeWidth;
                    posY = (0.5f - v) * planeHeight;
                }
                mVertices.push_back(posX);
                mVertices.push_back(posY);
                mVertices.push_back(posZ);
                mNormals.push_back(0.0f);
                mNormals.push_back(0.0f);
                mNormals.push_back(1.0f);
                mTexCoords.push_back(u);
                mTexCoords.push_back(1.0f - v);
            }
        }
        int frontVertexCount = (gridWidth + 1) * (gridHeight + 1);
        for (int y = 0; y < gridHeight; y++) {
            for (int x = 0; x < gridWidth; x++) {
                GLuint topLeft = y * (gridWidth + 1) + x;
                GLuint topRight = topLeft + 1;
                GLuint bottomLeft = (y + 1) * (gridWidth + 1) + x;
                GLuint bottomRight = bottomLeft + 1;
                mIndices.push_back(topLeft);
                mIndices.push_back(bottomLeft);
                mIndices.push_back(topRight);
                mIndices.push_back(topRight);
                mIndices.push_back(bottomLeft);
                mIndices.push_back(bottomRight);
            }
        }
        GLuint backStart = mVertices.size() / 3;
        float backZ = -halfThickness;
        for (int y = 0; y <= gridHeight; y++) {
            for (int x = 0; x <= gridWidth; x++) {
                float u = (float)x / gridWidth;
                float v = (float)y / gridHeight;
                float posX = (u - 0.5f) * planeWidth;
                float posY = (0.5f - v) * planeHeight;
                float posZ = backZ;
                mVertices.push_back(posX);
                mVertices.push_back(posY);
                mVertices.push_back(posZ);
                mNormals.push_back(0.0f);
                mNormals.push_back(0.0f);
                mNormals.push_back(-1.0f);
                mTexCoords.push_back(-1.0f);
                mTexCoords.push_back(-1.0f);
            }
        }
        for (int y = 0; y < gridHeight; y++) {
            for (int x = 0; x < gridWidth; x++) {
                GLuint topLeft = backStart + y * (gridWidth + 1) + x;
                GLuint topRight = topLeft + 1;
                GLuint bottomLeft = backStart + (y + 1) * (gridWidth + 1) + x;
                GLuint bottomRight = bottomLeft + 1;
                mIndices.push_back(topLeft);
                mIndices.push_back(topRight);
                mIndices.push_back(bottomLeft);
                mIndices.push_back(topRight);
                mIndices.push_back(bottomRight);
                mIndices.push_back(bottomLeft);
            }
        }
        for (int x = 0; x < gridWidth; x++) {
            GLuint frontBL = x;
            GLuint frontBR = x + 1;
            GLuint backBL = backStart + x;
            GLuint backBR = backStart + x + 1;
            mIndices.push_back(frontBL);
            mIndices.push_back(backBL);
            mIndices.push_back(frontBR);
            mIndices.push_back(frontBR);
            mIndices.push_back(backBL);
            mIndices.push_back(backBR);
        }
        for (int x = 0; x < gridWidth; x++) {
            GLuint frontTL = gridHeight * (gridWidth + 1) + x;
            GLuint frontTR = frontTL + 1;
            GLuint backTL = backStart + gridHeight * (gridWidth + 1) + x;
            GLuint backTR = backTL + 1;
            mIndices.push_back(frontTL);
            mIndices.push_back(frontTR);
            mIndices.push_back(backTL);
            mIndices.push_back(frontTR);
            mIndices.push_back(backTR);
            mIndices.push_back(backTL);
        }
        for (int y = 0; y < gridHeight; y++) {
            GLuint frontTL = y * (gridWidth + 1);
            GLuint frontBL = (y + 1) * (gridWidth + 1);
            GLuint backTL = backStart + y * (gridWidth + 1);
            GLuint backBL = backStart + (y + 1) * (gridWidth + 1);
            mIndices.push_back(frontTL);
            mIndices.push_back(frontBL);
            mIndices.push_back(backTL);
            mIndices.push_back(frontBL);
            mIndices.push_back(backBL);
            mIndices.push_back(backTL);
        }
        for (int y = 0; y < gridHeight; y++) {
            GLuint frontTR = y * (gridWidth + 1) + gridWidth;
            GLuint frontBR = (y + 1) * (gridWidth + 1) + gridWidth;
            GLuint backTR = backStart + y * (gridWidth + 1) + gridWidth;
            GLuint backBR = backStart + (y + 1) * (gridWidth + 1) + gridWidth;
            mIndices.push_back(frontTR);
            mIndices.push_back(backTR);
            mIndices.push_back(frontBR);
            mIndices.push_back(frontBR);
            mIndices.push_back(backTR);
            mIndices.push_back(backBR);
        }
        numFaces = mIndices.size() / 3;
        recalculateFrontNormals(gridWidth, gridHeight);
        std::cout << "Generated: " << (mVertices.size()/3) << " vertices, "
                  << numFaces << " triangles" << std::endl;
    }


    void translate(const glm::vec3& direction) {
        for (size_t i = 0; i < mVertices.size(); i += 3) {
            mVertices[i]     += direction.x;
            mVertices[i + 1] += direction.y;
            mVertices[i + 2] += direction.z;
        }
    }

};

inline void setUp(mCutMesh& srcMesh) {
    while (glGetError() != GL_NO_ERROR) {}
    if (srcMesh.mVertices.empty() || srcMesh.mIndices.empty()) {

        return;
    }

    if (srcMesh.VAO != 0) {
        glDeleteVertexArrays(1, &srcMesh.VAO);
        srcMesh.VAO = 0;
    }
    if (srcMesh.VBO != 0) {
        glDeleteBuffers(1, &srcMesh.VBO);
        srcMesh.VBO = 0;
    }
    if (srcMesh.EBO != 0) {
        glDeleteBuffers(1, &srcMesh.EBO);
        srcMesh.EBO = 0;
    }
    if (srcMesh.NBO != 0) {
        glDeleteBuffers(1, &srcMesh.NBO);
        srcMesh.NBO = 0;
    }
    if (srcMesh.TBO != 0) {
        glDeleteBuffers(1, &srcMesh.TBO);
        srcMesh.TBO = 0;
    }

    std::vector<float> vertices(srcMesh.mVertices.size());
    std::vector<GLuint> indices(srcMesh.mIndices.size());
    for(size_t i = 0; i < srcMesh.mVertices.size(); i++) {
        vertices[i] = srcMesh.mVertices[i];
    }
    for(size_t i = 0; i < srcMesh.mIndices.size(); i++) {
        indices[i] = static_cast<GLuint>(srcMesh.mIndices[i]);
    }
    size_t vertexCount = vertices.size() / 3;
    for (size_t i = 0; i < indices.size(); i++) {
        if (indices[i] >= vertexCount) {
            std::cerr << "Error: Index out of range at " << i << ": " << indices[i]
                      << " (vertex count: " << vertexCount << ")" << std::endl;
            return;
        }
    }
    std::vector<float> normals(vertices.size(), 0.0f);
    if (!srcMesh.mNormals.empty() && srcMesh.mNormals.size() == vertices.size()) {
        normals = srcMesh.mNormals;
    } else {
        for (size_t i = 0; i < indices.size(); i += 3) {
            GLuint i0 = indices[i];
            GLuint i1 = indices[i + 1];
            GLuint i2 = indices[i + 2];
            glm::vec3 v0(vertices[i0 * 3], vertices[i0 * 3 + 1], vertices[i0 * 3 + 2]);
            glm::vec3 v1(vertices[i1 * 3], vertices[i1 * 3 + 1], vertices[i1 * 3 + 2]);
            glm::vec3 v2(vertices[i2 * 3], vertices[i2 * 3 + 1], vertices[i2 * 3 + 2]);
            glm::vec3 edge1 = v1 - v0;
            glm::vec3 edge2 = v2 - v0;
            glm::vec3 normal = glm::normalize(glm::cross(edge1, edge2));
            for (GLuint idx : {i0, i1, i2}) {
                normals[idx * 3]     += normal.x;
                normals[idx * 3 + 1] += normal.y;
                normals[idx * 3 + 2] += normal.z;
            }
        }
        for (size_t i = 0; i < normals.size(); i += 3) {
            glm::vec3 n(normals[i], normals[i + 1], normals[i + 2]);
            float length = glm::length(n);
            if (length > 0.0001f) {
                n /= length;
            } else {
                n = glm::vec3(0.0f, 1.0f, 0.0f);
            }
            normals[i]     = n.x;
            normals[i + 1] = n.y;
            normals[i + 2] = n.z;
        }
    }
    glGenVertexArrays(1, &srcMesh.VAO);
    glGenBuffers(1, &srcMesh.VBO);
    glGenBuffers(1, &srcMesh.EBO);
    glGenBuffers(1, &srcMesh.NBO);
    glGenBuffers(1, &srcMesh.TBO);
    glBindVertexArray(srcMesh.VAO);
    glBindBuffer(GL_ARRAY_BUFFER, srcMesh.VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(GLfloat), vertices.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, (void*)0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, srcMesh.NBO);
    glBufferData(GL_ARRAY_BUFFER, normals.size() * sizeof(GLfloat), normals.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, (void*)0);
    glEnableVertexAttribArray(1);
    if (!srcMesh.mTexCoords.empty()) {
        glBindBuffer(GL_ARRAY_BUFFER, srcMesh.TBO);
        glBufferData(GL_ARRAY_BUFFER, srcMesh.mTexCoords.size() * sizeof(GLfloat),
                     srcMesh.mTexCoords.data(), GL_STATIC_DRAW);
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, (void*)0);
        glEnableVertexAttribArray(2);
    }
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, srcMesh.EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(GLuint), indices.data(), GL_STATIC_DRAW);
    glBindVertexArray(0);
}
#endif
