#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>
#include <glm/glm.hpp>

namespace cmdr {
namespace aaa {

struct AABB {
    glm::vec3 min;
    glm::vec3 max;
    AABB() : min(FLT_MAX), max(-FLT_MAX) {}
    void expand(const glm::vec3& point) { min = glm::min(min, point); max = glm::max(max, point); }
    void expand(const AABB& box) { min = glm::min(min, box.min); max = glm::max(max, box.max); }
    glm::vec3 center() const { return (min + max) * 0.5f; }
    bool intersectRay(const glm::vec3& origin, const glm::vec3& direction) const {
        glm::vec3 invDir = 1.0f / direction;
        glm::vec3 t0 = (min - origin) * invDir;
        glm::vec3 t1 = (max - origin) * invDir;
        glm::vec3 tmin = glm::min(t0, t1);
        glm::vec3 tmax = glm::max(t0, t1);
        float tNear = glm::max(glm::max(tmin.x, tmin.y), tmin.z);
        float tFar = glm::min(glm::min(tmax.x, tmax.y), tmax.z);
        return tNear <= tFar && tFar >= 0.0f;
    }
};

struct BVHNode {
    AABB bbox;
    int leftChild;
    int rightChild;
    int triangleStart;
    int triangleCount;
    BVHNode() : leftChild(-1), rightChild(-1), triangleStart(-1), triangleCount(0) {}
    bool isLeaf() const { return leftChild == -1 && rightChild == -1; }
};

struct Triangle {
    glm::vec3 v0, v1, v2;
    int originalIndex;
};

class BVHTree {
public:
    std::vector<BVHNode> nodes;
    std::vector<Triangle> triangles;

    void build(const std::vector<float>& vertices, const std::vector<uint32_t>& indices) {
        triangles.clear();
        nodes.clear();
        for (size_t i = 0; i < indices.size(); i += 3) {
            Triangle tri;
            tri.v0 = glm::vec3(vertices[indices[i] * 3], vertices[indices[i] * 3 + 1], vertices[indices[i] * 3 + 2]);
            tri.v1 = glm::vec3(vertices[indices[i + 1] * 3], vertices[indices[i + 1] * 3 + 1], vertices[indices[i + 1] * 3 + 2]);
            tri.v2 = glm::vec3(vertices[indices[i + 2] * 3], vertices[indices[i + 2] * 3 + 1], vertices[indices[i + 2] * 3 + 2]);
            tri.originalIndex = (int)(i / 3);
            triangles.push_back(tri);
        }
        if (triangles.empty()) return;
        nodes.reserve(triangles.size() * 2);
        buildRecursive(0, (int)triangles.size(), 0);
    }

private:
    int buildRecursive(int start, int end, int depth) {
        int nodeIdx = (int)nodes.size();
        nodes.emplace_back();
        BVHNode& node = nodes[nodeIdx];
        for (int i = start; i < end; i++) {
            node.bbox.expand(triangles[i].v0);
            node.bbox.expand(triangles[i].v1);
            node.bbox.expand(triangles[i].v2);
        }
        int count = end - start;
        if (count <= 4 || depth > 20) {
            node.triangleStart = start;
            node.triangleCount = count;
            return nodeIdx;
        }
        glm::vec3 extent = node.bbox.max - node.bbox.min;
        int axis = 0;
        if (extent.y > extent.x) axis = 1;
        if (extent.z > extent[axis]) axis = 2;
        int mid = (start + end) / 2;
        std::nth_element(triangles.begin() + start, triangles.begin() + mid, triangles.begin() + end,
                         [axis](const Triangle& a, const Triangle& b) {
                             glm::vec3 ca = (a.v0 + a.v1 + a.v2) / 3.0f;
                             glm::vec3 cb = (b.v0 + b.v1 + b.v2) / 3.0f;
                             return ca[axis] < cb[axis];
                         });

        const int l = buildRecursive(start, mid, depth + 1);
        const int r = buildRecursive(mid, end, depth + 1);
        nodes[nodeIdx].leftChild = l;
        nodes[nodeIdx].rightChild = r;
        return nodeIdx;
    }
};

inline float closestHitBVH(const BVHTree& bvh, const glm::vec3& cam_pos, const glm::vec3& dir, std::vector<int>& bvhStack, int* hitTri = nullptr) {
    float closestHit = FLT_MAX; int best = -1;
    if (bvh.nodes.empty()) { if (hitTri) *hitTri = -1; return closestHit; }
    bvhStack.clear();
    bvhStack.push_back(0);
    while (!bvhStack.empty()) {
        int nodeIdx = bvhStack.back();
        bvhStack.pop_back();
        const BVHNode& node = bvh.nodes[nodeIdx];
        if (!node.bbox.intersectRay(cam_pos, dir)) continue;
        if (node.isLeaf()) {
            for (int ti = 0; ti < node.triangleCount; ti++) {
                const Triangle& tri = bvh.triangles[node.triangleStart + ti];
                glm::vec3 e1 = tri.v1 - tri.v0;
                glm::vec3 e2 = tri.v2 - tri.v0;
                glm::vec3 h = glm::cross(dir, e2);
                float a = glm::dot(e1, h);
                if (std::abs(a) < 1e-8f) continue;
                float fInv = 1.0f / a;
                glm::vec3 s = cam_pos - tri.v0;
                float u = fInv * glm::dot(s, h);
                if (u < 0.0f || u > 1.0f) continue;
                glm::vec3 q = glm::cross(s, e1);
                float vv = fInv * glm::dot(dir, q);
                if (vv < 0.0f || u + vv > 1.0f) continue;
                float t = fInv * glm::dot(e2, q);
                if (t > 1e-4f && t < closestHit) { closestHit = t; best = tri.originalIndex; }
            }
        } else {
            if (node.leftChild >= 0) bvhStack.push_back(node.leftChild);
            if (node.rightChild >= 0) bvhStack.push_back(node.rightChild);
        }
    }
    if (hitTri) *hitTri = best;
    return closestHit;
}

inline bool raycastPointVisible(const BVHTree& bvh, const glm::vec3& cam_pos, const glm::vec3& p, float diag, std::vector<int>& bvhStack,
                                float* tHitOut = nullptr, float* distOut = nullptr, int* hitTri = nullptr) {
    const float tol = 1e-3f * diag;
    glm::vec3 dvec = p - cam_pos;
    float dist = glm::length(dvec);
    if (distOut) *distOut = dist;
    if (dist < 1e-9f) { if (tHitOut) *tHitOut = 0.0f; if (hitTri) *hitTri = -1; return true; }
    glm::vec3 dir = dvec / dist;
    const float closestHit = closestHitBVH(bvh, cam_pos, dir, bvhStack, hitTri);
    if (tHitOut) *tHitOut = closestHit;
    return closestHit >= dist - tol;
}

inline void raycastVisibilityBVH(const std::vector<float>& V, const BVHTree& bvh, const glm::vec3& cam_pos, float diag, std::vector<uint8_t>& visible) {
    const int n = (int)(V.size() / 3);
    visible.assign((size_t)n, 0);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<int> bvhStack;
        bvhStack.reserve(64);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; i++) {
            glm::vec3 v(V[(size_t)i * 3], V[(size_t)i * 3 + 1], V[(size_t)i * 3 + 2]);
            visible[(size_t)i] = raycastPointVisible(bvh, cam_pos, v, diag, bvhStack) ? 1 : 0;
        }
    }
}

}
}
