#pragma once

#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cfloat>

#include <GL/glew.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <Eigen/Dense>

#include "mCutMesh.h"

namespace Reg3D {

struct UmeyamaResult {
    glm::mat4 transformation;
    float scale;
    int correspondenceCount;
    float averageError;
    bool success;

    UmeyamaResult()
        : transformation(1.0f)
        , scale(1.0f)
        , correspondenceCount(0)
        , averageError(0.0f)
        , success(false) {}
};

inline int g_maxCorrespondenceMarkers = 20;

struct AABB {
    glm::vec3 min;
    glm::vec3 max;

    AABB() : min(FLT_MAX), max(-FLT_MAX) {}

    void expand(const glm::vec3& point) {
        min = glm::min(min, point);
        max = glm::max(max, point);
    }

    void expand(const AABB& box) {
        min = glm::min(min, box.min);
        max = glm::max(max, box.max);
    }

    glm::vec3 center() const {
        return (min + max) * 0.5f;
    }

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

    bool isLeaf() const {
        return leftChild == -1 && rightChild == -1;
    }
};

struct Triangle {
    glm::vec3 v0, v1, v2;
    int originalIndex;
};

class BVHTree {
public:
    std::vector<BVHNode> nodes;
    std::vector<Triangle> triangles;

    void build(const std::vector<GLfloat>& vertices, const std::vector<GLuint>& indices) {
        triangles.clear();
        nodes.clear();

        for (size_t i = 0; i < indices.size(); i += 3) {
            Triangle tri;
            tri.v0 = glm::vec3(vertices[indices[i] * 3],
                               vertices[indices[i] * 3 + 1],
                               vertices[indices[i] * 3 + 2]);
            tri.v1 = glm::vec3(vertices[indices[i + 1] * 3],
                               vertices[indices[i + 1] * 3 + 1],
                               vertices[indices[i + 1] * 3 + 2]);
            tri.v2 = glm::vec3(vertices[indices[i + 2] * 3],
                               vertices[indices[i + 2] * 3 + 1],
                               vertices[indices[i + 2] * 3 + 2]);
            tri.originalIndex = i / 3;
            triangles.push_back(tri);
        }

        if (triangles.empty()) return;

        nodes.reserve(triangles.size() * 2);
        buildRecursive(0, triangles.size(), 0);
    }

    int countIntersections(const glm::vec3& origin, const glm::vec3& direction) const {
        if (nodes.empty()) return 0;
        return countIntersectionsRecursive(0, origin, direction);
    }

private:
    int buildRecursive(int start, int end, int depth) {
        int nodeIdx = nodes.size();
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
        std::nth_element(triangles.begin() + start,
                         triangles.begin() + mid,
                         triangles.begin() + end,
                         [axis](const Triangle& a, const Triangle& b) {
                             glm::vec3 ca = (a.v0 + a.v1 + a.v2) / 3.0f;
                             glm::vec3 cb = (b.v0 + b.v1 + b.v2) / 3.0f;
                             return ca[axis] < cb[axis];
                         });

        node.leftChild = buildRecursive(start, mid, depth + 1);
        node.rightChild = buildRecursive(mid, end, depth + 1);

        return nodeIdx;
    }

    int countIntersectionsRecursive(int nodeIdx, const glm::vec3& origin, const glm::vec3& direction) const {
        const BVHNode& node = nodes[nodeIdx];

        if (!node.bbox.intersectRay(origin, direction)) {
            return 0;
        }

        if (node.isLeaf()) {
            int count = 0;
            const float EPSILON = 0.0000001f;

            for (int i = 0; i < node.triangleCount; i++) {
                const Triangle& tri = triangles[node.triangleStart + i];

                glm::vec3 edge1 = tri.v1 - tri.v0;
                glm::vec3 edge2 = tri.v2 - tri.v0;
                glm::vec3 h = glm::cross(direction, edge2);
                float a = glm::dot(edge1, h);

                if (a > -EPSILON && a < EPSILON) continue;

                float f = 1.0f / a;
                glm::vec3 s = origin - tri.v0;
                float u = f * glm::dot(s, h);

                if (u < 0.0f || u > 1.0f) continue;

                glm::vec3 q = glm::cross(s, edge1);
                float v = f * glm::dot(direction, q);

                if (v < 0.0f || u + v > 1.0f) continue;

                float t = f * glm::dot(edge2, q);

                if (t > EPSILON) {
                    count++;
                }
            }
            return count;
        }

        int leftCount = countIntersectionsRecursive(node.leftChild, origin, direction);
        int rightCount = countIntersectionsRecursive(node.rightChild, origin, direction);

        return leftCount + rightCount;
    }
};

struct SurfaceVertexCache {
    std::vector<std::vector<size_t>> surfaceVertexIndices;
    std::vector<std::string> cachedMeshNames;
    std::vector<BVHTree> bvhTrees;
    bool isValid;
    size_t meshCount;

    SurfaceVertexCache() : isValid(false), meshCount(0) {}
};

static SurfaceVertexCache g_surfaceCache;

inline bool isCacheValid(const std::vector<std::string>& meshNames) {
    if (!g_surfaceCache.isValid) return false;
    if (g_surfaceCache.meshCount != meshNames.size()) return false;
    if (g_surfaceCache.cachedMeshNames.size() != meshNames.size()) return false;

    for (size_t i = 0; i < meshNames.size(); i++) {
        if (g_surfaceCache.cachedMeshNames[i] != meshNames[i]) {
            return false;
        }
    }

    return true;
}

inline bool isPointInsideMeshUsingBVH(
    const glm::vec3& point,
    const BVHTree& bvh) {

    std::vector<glm::vec3> test_directions = {
        glm::vec3(1.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, 1.0f),
        glm::normalize(glm::vec3(1.0f, 1.0f, 1.0f))
    };

    int internal_votes = 0;

    for (const auto& direction : test_directions) {
        int intersection_count = bvh.countIntersections(point, direction);

        if ((intersection_count % 2) == 1) {
            internal_votes++;
        }
    }

    return internal_votes > (int)(test_directions.size() / 2);
}

static const std::vector<glm::vec3> ICOSAHEDRON_DIRECTIONS = {
    glm::normalize(glm::vec3( 0.000f,  1.000f,  1.618f)),
    glm::normalize(glm::vec3( 0.000f,  1.000f, -1.618f)),
    glm::normalize(glm::vec3( 0.000f, -1.000f,  1.618f)),
    glm::normalize(glm::vec3( 0.000f, -1.000f, -1.618f)),
    glm::normalize(glm::vec3( 1.618f,  0.000f,  1.000f)),
    glm::normalize(glm::vec3( 1.618f,  0.000f, -1.000f)),
    glm::normalize(glm::vec3(-1.618f,  0.000f,  1.000f)),
    glm::normalize(glm::vec3(-1.618f,  0.000f, -1.000f)),
    glm::normalize(glm::vec3( 1.000f,  1.618f,  0.000f)),
    glm::normalize(glm::vec3( 1.000f, -1.618f,  0.000f)),
    glm::normalize(glm::vec3(-1.000f,  1.618f,  0.000f)),
    glm::normalize(glm::vec3(-1.000f, -1.618f,  0.000f))
};

struct VertexCluster {
    int clusterId;
    glm::vec3 viewDirection;
    std::vector<int> visibleVertexIndices;
    std::vector<glm::vec3> visibleVertices;
    glm::vec3 clusterCentroid;

    VertexCluster() : clusterId(-1), clusterCentroid(0.0f) {}

};

struct RaycastClusteringResult {
    std::vector<VertexCluster> clusters;
    glm::vec3 meshCentroid;
    float meshScale;

    RaycastClusteringResult() : meshCentroid(0.0f), meshScale(0.0f) {}

};

class RaycastClusterer {
private:
    const BVHTree& bvh;

public:
    RaycastClusterer(const BVHTree& bvhTree) : bvh(bvhTree) {}

private:

};

}

struct RegistrationData {

#ifdef _WIN32
#undef IDLE
#undef SELECTING_BOARD_POINTS
#undef SELECTING_OBJECT_POINTS
#undef READY_TO_REGISTER
#undef REGISTERED
#undef REFINING
#endif
    enum State {
        IDLE,
        SELECTING_BOARD_POINTS,
        SELECTING_OBJECT_POINTS,
        READY_TO_REGISTER,
        REGISTERED,
        REFINING
    };

    enum InitRotPreset {
        PRESET_BASE          = 0,
        PRESET_BASE_UP       = 1,
        PRESET_BASE_UP_R     = 2,
        PRESET_BASE_R        = 3,
        PRESET_BASE_DN_R     = 4,
        PRESET_BASE_DN       = 5,
        PRESET_BASE_DN_L     = 6,
        PRESET_BASE_L        = 7,
        PRESET_BASE_UP_L     = 8,

        PRESET_BASE_UP_R_FAR = 9,
        PRESET_BASE_R_FAR    = 10,
        PRESET_BASE_DN_R_FAR = 11,
        PRESET_BASE_UP_L_FAR = 12,
        PRESET_BASE_L_FAR    = 13,
        PRESET_BASE_DN_L_FAR = 14,
        PRESET_COUNT
    };

    static const char* presetName(InitRotPreset p) {
        switch (p) {
        case PRESET_BASE:          return "Base";
        case PRESET_BASE_UP:       return "Up";
        case PRESET_BASE_UP_R:     return "Up-R";
        case PRESET_BASE_R:        return "Right";
        case PRESET_BASE_DN_R:     return "Dn-R";
        case PRESET_BASE_DN:       return "Down";
        case PRESET_BASE_DN_L:     return "Dn-L";
        case PRESET_BASE_L:        return "Left";
        case PRESET_BASE_UP_L:     return "Up-L";

        case PRESET_BASE_UP_R_FAR: return "Up-R+";
        case PRESET_BASE_R_FAR:    return "Right+";
        case PRESET_BASE_DN_R_FAR: return "Dn-R+";
        case PRESET_BASE_UP_L_FAR: return "Up-L+";
        case PRESET_BASE_L_FAR:    return "Left+";
        case PRESET_BASE_DN_L_FAR: return "Dn-L+";
        default:                   return "Unknown";
        }
    }

    InitRotPreset initRotPreset = PRESET_BASE;

    enum InitRotPosition {
        POS_CENTER = 0,
        POS_RIGHT  = 1,
        POS_LEFT   = 2,
        POS_COUNT
    };

    InitRotPosition initRotPosition = POS_CENTER;

    State state = IDLE;
    std::vector<glm::vec3> boardPoints;
    std::vector<glm::vec3> objectPoints;

    std::vector<int> objectVertIdx;

    glm::mat4 registrationMatrix = glm::mat4(1.0f);
    glm::mat4 appliedTransform    = glm::mat4(1.0f);
    bool useRegistration = false;
    float averageError = 0.0f;
    float rmse = 0.0f;
    float maxError = 0.0f;
    float scaleFactor = 1.0f;

    float fitness       = 0.0f;
    float icpRmse       = 0.0f;
    int   bestIteration = 0;

    int   refineCount        = 0;
    float refineInitialRMSE  = 0.0f;
    float refineBestRMSE     = 0.0f;
    int   refineBestIteration = 0;

    float compRmse        = 0.0f;
    float compAvgError    = 0.0f;
    float compMaxError    = 0.0f;
    float compMaxS2T      = 0.0f;
    float compHausdorff   = 0.0f;
    float sil2DHausdorff  = 0.0f;
    float compIoU2D       = 0.0f;
    int   compCount       = 0;
    std::vector<glm::vec3> compSource;
    std::vector<glm::vec3> compTarget;

    int targetPointCount = 3;

    void reset() {
        boardPoints.clear();
        objectPoints.clear();
        objectVertIdx.clear();
        state = IDLE;
        useRegistration = false;
        registrationMatrix = glm::mat4(1.0f);
        averageError = 0.0f;
        rmse = 0.0f;
        maxError = 0.0f;
        scaleFactor = 1.0f;
        fitness = 0.0f;
        icpRmse = 0.0f;
        bestIteration = 0;
        refineCount = 0;
        refineInitialRMSE = 0.0f;
        refineBestRMSE = 0.0f;
        refineBestIteration = 0;
        compRmse = 0.0f;
        compAvgError = 0.0f;
        compMaxError = 0.0f;
        compMaxS2T = 0.0f;
        compHausdorff = 0.0f;
        sil2DHausdorff = 0.0f;
        compCount = 0;
        compSource.clear();
        compTarget.clear();
    }

};

inline glm::vec3 computeMeshCentroidFromVertices(const std::vector<GLfloat>& verts) {
    glm::vec3 sum(0.0f);
    int count = (int)verts.size() / 3;
    if (count == 0) return sum;
    for (int i = 0; i < count; i++) {
        sum.x += verts[i * 3 + 0];
        sum.y += verts[i * 3 + 1];
        sum.z += verts[i * 3 + 2];
    }
    return sum / (float)count;
}

inline glm::mat4 getPresetRotation(
    RegistrationData::InitRotPreset preset,
    const glm::vec3& centroid,
    const glm::vec3& d_lr,
    const glm::vec3& d_cc,
    float scale_factor = 1.0f,
    const glm::vec3& position_translation = glm::vec3(0.0f))
{

    float dx = 0.0f, dy = 0.0f;
    switch (preset) {
    case RegistrationData::PRESET_BASE:          dx =  0.0f; dy =  0.0f; break;
    case RegistrationData::PRESET_BASE_UP:       dx =  0.0f; dy = +1.0f; break;
    case RegistrationData::PRESET_BASE_UP_R:     dx = +1.0f; dy = +1.0f; break;
    case RegistrationData::PRESET_BASE_R:        dx = +1.0f; dy =  0.0f; break;
    case RegistrationData::PRESET_BASE_DN_R:     dx = +1.0f; dy = -1.0f; break;
    case RegistrationData::PRESET_BASE_DN:       dx =  0.0f; dy = -1.0f; break;
    case RegistrationData::PRESET_BASE_DN_L:     dx = -1.0f; dy = -1.0f; break;
    case RegistrationData::PRESET_BASE_L:        dx = -1.0f; dy =  0.0f; break;
    case RegistrationData::PRESET_BASE_UP_L:     dx = -1.0f; dy = +1.0f; break;

    case RegistrationData::PRESET_BASE_UP_R_FAR: dx = +2.0f; dy = +1.0f; break;
    case RegistrationData::PRESET_BASE_R_FAR:    dx = +2.0f; dy =  0.0f; break;
    case RegistrationData::PRESET_BASE_DN_R_FAR: dx = +2.0f; dy = -1.0f; break;
    case RegistrationData::PRESET_BASE_UP_L_FAR: dx = -2.0f; dy = +1.0f; break;
    case RegistrationData::PRESET_BASE_L_FAR:    dx = -2.0f; dy =  0.0f; break;
    case RegistrationData::PRESET_BASE_DN_L_FAR: dx = -2.0f; dy = -1.0f; break;
    default: break;
    }

    const float lr_len = glm::length(d_lr);
    const float cc_len = glm::length(d_cc);
    if (lr_len < 1e-6f || cc_len < 1e-6f) {
        std::cerr << "[InitRot] getPresetRotation: d_lr or d_cc is zero. "
                  << "Returning identity. (Did you call recomputeLiverCC() / "
                     "recomputeLiverLR() first?)" << std::endl;
        return glm::mat4(1.0f);
    }
    glm::vec3 e1 = d_lr / lr_len;
    glm::vec3 e3 = d_cc / cc_len;
    glm::vec3 e2 = glm::cross(e3, e1);
    const float e2_len = glm::length(e2);
    if (e2_len < 1e-6f) {
        std::cerr << "[InitRot] getPresetRotation: d_lr and d_cc are parallel "
                  << "(cross product near zero). Returning identity." << std::endl;
        return glm::mat4(1.0f);
    }
    e2 = e2 / e2_len;

    e1 = glm::cross(e2, e3);

    glm::mat4 R_base(1.0f);
    R_base[0] = glm::vec4(e1.x, e2.x, e3.x, 0.0f);
    R_base[1] = glm::vec4(e1.y, e2.y, e3.y, 0.0f);
    R_base[2] = glm::vec4(e1.z, e2.z, e3.z, 0.0f);
    R_base[3] = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);

    const float kTiltDeg = 20.0f;
    const float kTiltRad = glm::radians(kTiltDeg);
    glm::mat4 Ry = glm::rotate(glm::mat4(1.0f),
                               dx * kTiltRad,
                               glm::vec3(0.0f, 1.0f, 0.0f));
    glm::mat4 Rx = glm::rotate(glm::mat4(1.0f),
                               -dy * kTiltRad,
                               glm::vec3(1.0f, 0.0f, 0.0f));
    glm::mat4 R_offset = Rx * Ry;

    glm::mat4 toOrigin   = glm::translate(glm::mat4(1.0f), -centroid);
    glm::mat4 fromOrigin = glm::translate(glm::mat4(1.0f),  centroid);

    glm::mat4 S = glm::scale(glm::mat4(1.0f), glm::vec3(scale_factor));

    glm::mat4 T_pos = glm::translate(glm::mat4(1.0f), position_translation);

    return T_pos * fromOrigin * R_offset * R_base * S * toOrigin;
}

inline void applyMatrixToMeshVerticesAndNormals(
    mCutMesh* mesh,
    const glm::mat4& transform)
{
    if (!mesh || mesh->mVertices.empty()) return;

    glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(transform)));

    for (size_t i = 0; i + 2 < mesh->mVertices.size(); i += 3) {
        glm::vec4 v(mesh->mVertices[i],
                    mesh->mVertices[i+1],
                    mesh->mVertices[i+2], 1.0f);
        v = transform * v;
        mesh->mVertices[i]   = v.x;
        mesh->mVertices[i+1] = v.y;
        mesh->mVertices[i+2] = v.z;
    }

    if (!mesh->mNormals.empty()) {
        for (size_t i = 0; i + 2 < mesh->mNormals.size(); i += 3) {
            glm::vec3 n(mesh->mNormals[i],
                        mesh->mNormals[i+1],
                        mesh->mNormals[i+2]);
            n = glm::normalize(normalMatrix * n);
            mesh->mNormals[i]   = n.x;
            mesh->mNormals[i+1] = n.y;
            mesh->mNormals[i+2] = n.z;
        }
    }
}
