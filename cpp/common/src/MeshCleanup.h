#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <vector>

#include <glm/glm.hpp>

#include "mCutMesh.h"

namespace Reg3DCustom {

struct CleanupStats {
    size_t trianglesBefore          = 0;
    size_t trianglesAfter           = 0;
    size_t verticesBefore           = 0;
    size_t verticesAfter            = 0;
    int    degenerateRemoved        = 0;
    int    spikeRemoved             = 0;
    int    silhouetteRemoved        = 0;
    int    componentsFound          = 0;
    int    componentsKept           = 0;
    int    componentTrianglesRemoved = 0;
    float  componentMinRatio        = 0.0f;
    float  edgeMedian               = 0.0f;
    float  spikeThreshold           = 0.0f;
    float  silhouetteCosThreshold   = 0.0f;
};

namespace cleanup_detail {

inline glm::vec3 vertAt(const mCutMesh& mesh, GLuint idx) {
    return glm::vec3(mesh.mVertices[idx * 3 + 0],
                     mesh.mVertices[idx * 3 + 1],
                     mesh.mVertices[idx * 3 + 2]);
}

}

inline int removeDegenerateTriangles(mCutMesh& mesh, float areaEps = 1e-16f) {
    std::vector<GLuint> keep;
    keep.reserve(mesh.mIndices.size());
    int removed = 0;
    for (size_t i = 0; i + 2 < mesh.mIndices.size(); i += 3) {
        GLuint a = mesh.mIndices[i    ];
        GLuint b = mesh.mIndices[i + 1];
        GLuint c = mesh.mIndices[i + 2];
        glm::vec3 va = cleanup_detail::vertAt(mesh, a);
        glm::vec3 vb = cleanup_detail::vertAt(mesh, b);
        glm::vec3 vc = cleanup_detail::vertAt(mesh, c);
        glm::vec3 n  = glm::cross(vb - va, vc - va);
        if (glm::dot(n, n) < areaEps) {
            ++removed;
            continue;
        }
        keep.push_back(a);
        keep.push_back(b);
        keep.push_back(c);
    }
    mesh.mIndices = std::move(keep);
    return removed;
}

inline float computeEdgeMedian(const mCutMesh& mesh) {
    std::vector<float> lens;
    lens.reserve(mesh.mIndices.size());
    for (size_t i = 0; i + 2 < mesh.mIndices.size(); i += 3) {
        glm::vec3 va = cleanup_detail::vertAt(mesh, mesh.mIndices[i    ]);
        glm::vec3 vb = cleanup_detail::vertAt(mesh, mesh.mIndices[i + 1]);
        glm::vec3 vc = cleanup_detail::vertAt(mesh, mesh.mIndices[i + 2]);
        lens.push_back(glm::length(vb - va));
        lens.push_back(glm::length(vc - vb));
        lens.push_back(glm::length(va - vc));
    }
    if (lens.empty()) return 0.0f;
    auto mid = lens.begin() + static_cast<ptrdiff_t>(lens.size() / 2);
    std::nth_element(lens.begin(), mid, lens.end());
    return *mid;
}

inline int removeLongEdgeTriangles(mCutMesh& mesh, float maxEdgeLen) {
    if (maxEdgeLen <= 0.0f) return 0;
    const float maxSq = maxEdgeLen * maxEdgeLen;
    std::vector<GLuint> keep;
    keep.reserve(mesh.mIndices.size());
    int removed = 0;
    for (size_t i = 0; i + 2 < mesh.mIndices.size(); i += 3) {
        GLuint a = mesh.mIndices[i    ];
        GLuint b = mesh.mIndices[i + 1];
        GLuint c = mesh.mIndices[i + 2];
        glm::vec3 va = cleanup_detail::vertAt(mesh, a);
        glm::vec3 vb = cleanup_detail::vertAt(mesh, b);
        glm::vec3 vc = cleanup_detail::vertAt(mesh, c);
        glm::vec3 e0 = vb - va;
        glm::vec3 e1 = vc - vb;
        glm::vec3 e2 = va - vc;
        float m = std::max({glm::dot(e0, e0),
                            glm::dot(e1, e1),
                            glm::dot(e2, e2)});
        if (m > maxSq) {
            ++removed;
            continue;
        }
        keep.push_back(a);
        keep.push_back(b);
        keep.push_back(c);
    }
    mesh.mIndices = std::move(keep);
    return removed;
}

inline int removeSilhouetteFaces(mCutMesh& mesh,
                                 float cosThreshold = 0.20f,
                                 const glm::vec3& cameraOrigin =
                                     glm::vec3(0.0f, 0.0f, 0.0f))
{
    std::vector<GLuint> keep;
    keep.reserve(mesh.mIndices.size());
    int removed = 0;
    for (size_t i = 0; i + 2 < mesh.mIndices.size(); i += 3) {
        GLuint a = mesh.mIndices[i    ];
        GLuint b = mesh.mIndices[i + 1];
        GLuint c = mesh.mIndices[i + 2];
        glm::vec3 va = cleanup_detail::vertAt(mesh, a);
        glm::vec3 vb = cleanup_detail::vertAt(mesh, b);
        glm::vec3 vc = cleanup_detail::vertAt(mesh, c);
        glm::vec3 cross = glm::cross(vb - va, vc - va);
        float clen = glm::length(cross);
        if (clen < 1e-12f) {

            ++removed;
            continue;
        }
        glm::vec3 normal   = cross / clen;
        glm::vec3 centroid = (va + vb + vc) / 3.0f;
        glm::vec3 viewDir  = centroid - cameraOrigin;
        float vlen = glm::length(viewDir);
        if (vlen < 1e-6f) {
            keep.push_back(a); keep.push_back(b); keep.push_back(c);
            continue;
        }
        viewDir /= vlen;
        float cosAng = std::abs(glm::dot(normal, viewDir));
        if (cosAng < cosThreshold) {
            ++removed;
            continue;
        }
        keep.push_back(a); keep.push_back(b); keep.push_back(c);
    }
    mesh.mIndices = std::move(keep);
    return removed;
}

inline int keepLargeComponents(mCutMesh& mesh,
                               int& numComponentsOut,
                               int& numComponentsKeptOut,
                               float minRatio = 0.005f)
{
    const size_t nV = mesh.mVertices.size() / 3;
    numComponentsOut    = 0;
    numComponentsKeptOut = 0;
    if (nV == 0 || mesh.mIndices.empty()) return 0;

    std::vector<std::vector<GLuint>> adj(nV);
    for (auto& v : adj) v.reserve(6);
    for (size_t i = 0; i + 2 < mesh.mIndices.size(); i += 3) {
        GLuint a = mesh.mIndices[i    ];
        GLuint b = mesh.mIndices[i + 1];
        GLuint c = mesh.mIndices[i + 2];
        if (a >= nV || b >= nV || c >= nV) continue;
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }

    std::vector<int> compId(nV, -1);
    std::vector<int> compSize;
    std::vector<GLuint> stack;
    stack.reserve(nV);
    int curComp = 0;

    for (size_t start = 0; start < nV; ++start) {
        if (compId[start] != -1) continue;
        if (adj[start].empty()) continue;
        stack.clear();
        stack.push_back(static_cast<GLuint>(start));
        compId[start] = curComp;
        int count = 0;
        while (!stack.empty()) {
            GLuint v = stack.back();
            stack.pop_back();
            ++count;
            for (GLuint nb : adj[v]) {
                if (compId[nb] == -1) {
                    compId[nb] = curComp;
                    stack.push_back(nb);
                }
            }
        }
        compSize.push_back(count);
        ++curComp;
    }

    numComponentsOut = curComp;
    if (curComp == 0) return 0;

    int largestSize = 0;
    for (int s : compSize) if (s > largestSize) largestSize = s;
    const int sizeThreshold =
        std::max(1, (int)std::ceil((double)largestSize * (double)minRatio));

    std::vector<uint8_t> keepComp(curComp, 0);
    int kept = 0;
    for (int i = 0; i < curComp; ++i) {
        if (compSize[i] >= sizeThreshold) {
            keepComp[i] = 1;
            ++kept;
        }
    }
    numComponentsKeptOut = kept;

    std::vector<int> sortedSizes = compSize;
    std::sort(sortedSizes.begin(), sortedSizes.end(), std::greater<int>());
    std::cout << "[MeshCleanup] component sizes (top 8 of " << curComp << "): ";
    for (int i = 0; i < (int)std::min<size_t>(8, sortedSizes.size()); ++i) {
        std::cout << sortedSizes[i] << " ";
    }
    std::cout << " threshold=" << sizeThreshold
              << " (=" << minRatio << " x largest " << largestSize << ")"
              << std::endl;

    if (kept == curComp) return 0;

    std::vector<GLuint> keep;
    keep.reserve(mesh.mIndices.size());
    int removed = 0;
    for (size_t i = 0; i + 2 < mesh.mIndices.size(); i += 3) {
        GLuint a = mesh.mIndices[i    ];
        GLuint b = mesh.mIndices[i + 1];
        GLuint c = mesh.mIndices[i + 2];
        if (compId[a] >= 0 && keepComp[compId[a]] &&
            compId[b] >= 0 && keepComp[compId[b]] &&
            compId[c] >= 0 && keepComp[compId[c]]) {
            keep.push_back(a);
            keep.push_back(b);
            keep.push_back(c);
        } else {
            ++removed;
        }
    }
    mesh.mIndices = std::move(keep);
    return removed;
}

inline void compactVertices(mCutMesh& mesh) {
    const size_t nV = mesh.mVertices.size() / 3;
    if (nV == 0) return;

    std::vector<uint8_t> used(nV, 0);
    for (GLuint idx : mesh.mIndices) {
        if (idx < nV) used[idx] = 1;
    }

    std::vector<GLuint> oldToNew(nV, UINT32_MAX);
    GLuint newIdx = 0;
    for (size_t v = 0; v < nV; ++v) {
        if (used[v]) oldToNew[v] = newIdx++;
    }

    if (newIdx == nV) return;

    std::vector<GLfloat> newV(newIdx * 3);
    for (size_t v = 0; v < nV; ++v) {
        if (!used[v]) continue;
        GLuint ni = oldToNew[v];
        newV[ni * 3 + 0] = mesh.mVertices[v * 3 + 0];
        newV[ni * 3 + 1] = mesh.mVertices[v * 3 + 1];
        newV[ni * 3 + 2] = mesh.mVertices[v * 3 + 2];
    }
    mesh.mVertices = std::move(newV);

    if (mesh.mNormals.size() / 3 == nV) {
        std::vector<GLfloat> newN(newIdx * 3);
        for (size_t v = 0; v < nV; ++v) {
            if (!used[v]) continue;
            GLuint ni = oldToNew[v];
            newN[ni * 3 + 0] = mesh.mNormals[v * 3 + 0];
            newN[ni * 3 + 1] = mesh.mNormals[v * 3 + 1];
            newN[ni * 3 + 2] = mesh.mNormals[v * 3 + 2];
        }
        mesh.mNormals = std::move(newN);
    }

    if (mesh.mTexCoords.size() / 2 == nV) {
        std::vector<GLfloat> newT(newIdx * 2);
        for (size_t v = 0; v < nV; ++v) {
            if (!used[v]) continue;
            GLuint ni = oldToNew[v];
            newT[ni * 2 + 0] = mesh.mTexCoords[v * 2 + 0];
            newT[ni * 2 + 1] = mesh.mTexCoords[v * 2 + 1];
        }
        mesh.mTexCoords = std::move(newT);
    }

    for (auto& idx : mesh.mIndices) idx = oldToNew[idx];
}

inline CleanupStats cleanupOBJMesh(mCutMesh& mesh,
                                   float silhouetteCosThreshold = 0.20f,
                                   float longEdgeMultiplier      = 0.0f,
                                   float degenerateAreaEps       = 1e-16f,
                                   float componentMinRatio       = 0.3f)
{
    CleanupStats s;
    s.trianglesBefore = mesh.mIndices.size() / 3;
    s.verticesBefore  = mesh.mVertices.size() / 3;

    s.degenerateRemoved = removeDegenerateTriangles(mesh, degenerateAreaEps);

    s.silhouetteCosThreshold = silhouetteCosThreshold;
    s.silhouetteRemoved      = removeSilhouetteFaces(mesh,
                                                     silhouetteCosThreshold);

    if (longEdgeMultiplier > 0.0f) {
        s.edgeMedian     = computeEdgeMedian(mesh);
        s.spikeThreshold = s.edgeMedian * longEdgeMultiplier;
        s.spikeRemoved   = removeLongEdgeTriangles(mesh, s.spikeThreshold);
    }

    int ncomp = 0, nkept = 0;

    if (componentMinRatio > 0.0f) {
        s.componentTrianglesRemoved = keepLargeComponents(mesh, ncomp, nkept,
                                                          componentMinRatio);
    } else {

        s.componentTrianglesRemoved = keepLargeComponents(mesh, ncomp, nkept,
                                                           0.0f);
    }
    s.componentMinRatio         = componentMinRatio;
    s.componentsFound           = ncomp;
    s.componentsKept            = nkept;

    compactVertices(mesh);

    s.trianglesAfter = mesh.mIndices.size() / 3;
    s.verticesAfter  = mesh.mVertices.size() / 3;

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "[MeshCleanup] "
              << "triangles " << s.trianglesBefore << " -> " << s.trianglesAfter
              << "  (" << (100.0 * (double)s.trianglesAfter
                           / (double)std::max<size_t>(1, s.trianglesBefore))
              << "% kept),  "
              << "vertices " << s.verticesBefore  << " -> " << s.verticesAfter
              << std::endl;
    std::cout << "[MeshCleanup]   degenerate    : " << s.degenerateRemoved
              << "  (area<" << degenerateAreaEps << ")" << std::endl;
    std::cout << "[MeshCleanup]   silhouette    : " << s.silhouetteRemoved
              << "  (|cos(n,view)| < " << s.silhouetteCosThreshold << ")"
              << std::endl;
    if (longEdgeMultiplier > 0.0f) {
        std::cout << "[MeshCleanup]   long-edge     : " << s.spikeRemoved
                  << "  (edge>" << s.spikeThreshold
                  << " = median " << s.edgeMedian
                  << " x" << longEdgeMultiplier << ")" << std::endl;
    }
    std::cout << "[MeshCleanup]   isolated comp : " << s.componentTrianglesRemoved
              << "  (" << s.componentsFound << " component"
              << (s.componentsFound == 1 ? "" : "s") << " found, "
              << s.componentsKept << " kept, minRatio=" << s.componentMinRatio
              << (s.componentMinRatio > 0.0f ? "" : "  [FILTER DISABLED]")
              << ")" << std::endl;

    if (s.trianglesAfter < s.trianglesBefore * 4 / 5) {
        std::cerr << "[MeshCleanup] WARNING: "
                  << (100 - 100 * s.trianglesAfter
                      / std::max<size_t>(1, s.trianglesBefore))
                  << "% of triangles removed. "
                  << "Consider relaxing thresholds." << std::endl;
    }
    return s;
}

}
