#pragma once

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <cctype>
#include <cmath>

#include <glm/glm.hpp>

#include "mCutMesh.h"
#include "NoOpen3DRegistration.h"
#include "DepthUtils.h"

namespace Reg3DCustom {

struct CameraIntrinsics {
    float       fx = 0.0f, fy = 0.0f;
    float       cx = 0.0f, cy = 0.0f;
    int         width = 0, height = 0;
    std::string name;

    float k1 = 0.0f, k2 = 0.0f, k3 = 0.0f, k4 = 0.0f;
    float p1 = 0.0f, p2 = 0.0f;

    bool valid() const {
        return fx > 0.0f && fy > 0.0f && width > 0 && height > 0;
    }

    bool hasDistortion() const {
        const float eps = 1e-6f;
        return std::fabs(k1) > eps || std::fabs(k2) > eps ||
               std::fabs(k3) > eps || std::fabs(k4) > eps ||
               std::fabs(p1) > eps || std::fabs(p2) > eps;
    }



};

inline constexpr float OBJ_Y_SIGN_OPENGL = -1.0f;
inline constexpr float OBJ_Y_SIGN_OPENCV = +1.0f;

inline bool loadCameraIntrinsics(const std::string& path, CameraIntrinsics& K) {
    std::ifstream f(path);
    if (!f.is_open()) {

        return false;
    }

    auto toLower = [](std::string s) {
        for (auto& c : s) c = static_cast<char>(std::tolower(c));
        return s;
    };

    std::string line;
    while (std::getline(f, line)) {

        if (!line.empty() && line.back() == '\r') line.pop_back();

        size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos) continue;
        if (line[first] == '#')         continue;

        std::istringstream iss(line);
        std::string key;
        if (!(iss >> key)) continue;
        key = toLower(key);

        if      (key == "fx")     iss >> K.fx;
        else if (key == "fy")     iss >> K.fy;
        else if (key == "cx")     iss >> K.cx;
        else if (key == "cy")     iss >> K.cy;
        else if (key == "width")  iss >> K.width;
        else if (key == "height") iss >> K.height;
        else if (key == "name")   iss >> K.name;
        else if (key == "k1")     iss >> K.k1;
        else if (key == "k2")     iss >> K.k2;
        else if (key == "k3")     iss >> K.k3;
        else if (key == "k4")     iss >> K.k4;
        else if (key == "p1")     iss >> K.p1;
        else if (key == "p2")     iss >> K.p2;

    }

    if (!K.valid()) {
        std::cerr << "[CameraIntrinsics] incomplete or invalid: "
                  << path << std::endl;
        return false;
    }
    std::cout << "[CameraIntrinsics] loaded "
              << (K.name.empty() ? "(unnamed)" : K.name)
              << "  fx=" << K.fx << " fy=" << K.fy
              << " cx=" << K.cx << " cy=" << K.cy
              << "  " << K.width << "x" << K.height
              << "  (" << path << ")" << std::endl;
    if (K.hasDistortion()) {
        std::cout << "[CameraIntrinsics] distortion"
                  << "  k1=" << K.k1 << " k2=" << K.k2
                  << " k3=" << K.k3 << " k4=" << K.k4
                  << " p1=" << K.p1 << " p2=" << K.p2 << std::endl;
    }
    return true;
}

inline void computeVertexNormalsFromFaces(mCutMesh& mesh) {
    const size_t nV = mesh.mVertices.size() / 3;
    const size_t nI = mesh.mIndices.size();
    if (nV == 0 || nI < 3) {
        std::cerr << "[Normals] mesh has no faces -- skipping normal computation"
                  << std::endl;
        return;
    }

    mesh.mNormals.assign(nV * 3, 0.0f);

    auto vget = [&](GLuint idx) -> glm::vec3 {
        return glm::vec3(mesh.mVertices[idx * 3 + 0],
                         mesh.mVertices[idx * 3 + 1],
                         mesh.mVertices[idx * 3 + 2]);
    };

    for (size_t i = 0; i + 2 < nI; i += 3) {
        GLuint a = mesh.mIndices[i];
        GLuint b = mesh.mIndices[i + 1];
        GLuint c = mesh.mIndices[i + 2];
        glm::vec3 v0 = vget(a), v1 = vget(b), v2 = vget(c);
        glm::vec3 fn = glm::cross(v1 - v0, v2 - v0);

        mesh.mNormals[a*3+0] += fn.x; mesh.mNormals[a*3+1] += fn.y; mesh.mNormals[a*3+2] += fn.z;
        mesh.mNormals[b*3+0] += fn.x; mesh.mNormals[b*3+1] += fn.y; mesh.mNormals[b*3+2] += fn.z;
        mesh.mNormals[c*3+0] += fn.x; mesh.mNormals[c*3+1] += fn.y; mesh.mNormals[c*3+2] += fn.z;
    }

    int zeroCount = 0;
    for (size_t v = 0; v < nV; v++) {
        float nx = mesh.mNormals[v*3+0];
        float ny = mesh.mNormals[v*3+1];
        float nz = mesh.mNormals[v*3+2];
        float len = std::sqrt(nx*nx + ny*ny + nz*nz);
        if (len < 1e-12f) {
            mesh.mNormals[v*3+0] = 0.0f;
            mesh.mNormals[v*3+1] = 0.0f;
            mesh.mNormals[v*3+2] = 1.0f;
            zeroCount++;
        } else {
            float inv = 1.0f / len;
            mesh.mNormals[v*3+0] = nx * inv;
            mesh.mNormals[v*3+1] = ny * inv;
            mesh.mNormals[v*3+2] = nz * inv;
        }
    }
    std::cout << "[Normals] computed for " << nV << " vertices"
              << (zeroCount > 0 ? " (" + std::to_string(zeroCount) + " degenerate)" : "")
              << std::endl;
}

struct OBJExtractionStats {
    int kept         = 0;
    int z_filtered   = 0;
    int out_of_frame = 0;
    int out_of_mask  = 0;
};

inline std::shared_ptr<PointCloud> extractTargetFromOBJ(
    const mCutMesh& mesh,
    const CameraIntrinsics& K,
    float y_sign = OBJ_Y_SIGN_OPENGL,
    float zNear  = 0.1f,
    float zFar   = 5.0f,
    OBJExtractionStats* outStats = nullptr)
{
    auto cloud = std::make_shared<PointCloud>();

    if (!K.valid()) {
        std::cerr << "[extractTargetFromOBJ] invalid intrinsics -- aborting"
                  << std::endl;
        return cloud;
    }
    if (!g_boundaryDistMap.valid) {
        std::cerr << "[extractTargetFromOBJ] boundary map not built --"
                  << " call ensureBoundaryMap() first" << std::endl;
        return cloud;
    }

    const size_t nV = mesh.mVertices.size() / 3;
    const bool hasNormals = (mesh.mNormals.size() == mesh.mVertices.size());

    cloud->points.reserve(nV);
    cloud->boundaryDist.reserve(nV);
    if (hasNormals) cloud->normals.reserve(nV);

    const bool useInstMap = g_instrumentDistMap.valid &&
        g_instrumentDistMap.width  == g_boundaryDistMap.width &&
        g_instrumentDistMap.height == g_boundaryDistMap.height;
    if (g_instrumentDistMap.valid && !useInstMap) {
        std::cout << "[InstrumentMask] size mismatch ("
                  << g_instrumentDistMap.width  << "x" << g_instrumentDistMap.height
                  << " vs boundary "
                  << g_boundaryDistMap.width << "x" << g_boundaryDistMap.height
                  << ") -- disabled for this scene" << std::endl;
    }
    if (useInstMap) cloud->instrumentDist.reserve(nV);

    const bool useLabelMap = ensureTargetLabelMap() &&
        g_targetLabelMap.width  == g_boundaryDistMap.width &&
        g_targetLabelMap.height == g_boundaryDistMap.height;
    if (g_targetLabelMap.valid && !useLabelMap) {
        std::cout << "[LabelMap] size mismatch ("
                  << g_targetLabelMap.width << "x" << g_targetLabelMap.height
                  << " vs boundary "
                  << g_boundaryDistMap.width << "x" << g_boundaryDistMap.height
                  << ") -- disabled for this scene" << std::endl;
    }
    if (useLabelMap) cloud->labels.reserve(nV);

    OBJExtractionStats S;

    for (size_t i = 0; i < nV; i++) {
        float x = mesh.mVertices[i * 3 + 0];
        float y = mesh.mVertices[i * 3 + 1];
        float z = mesh.mVertices[i * 3 + 2];

        if (z <= 1e-6f || z < zNear || z > zFar) {
            S.z_filtered++;
            continue;
        }

        float u  = K.fx *          x  / z + K.cx;
        float vv = K.fy * (y_sign * y) / z + K.cy;
        int pu = (int)std::lround(u);
        int pv = (int)std::lround(vv);

        if (pu < 0 || pu >= K.width || pv < 0 || pv >= K.height) {
            S.out_of_frame++;
            continue;
        }

        float bd = g_boundaryDistMap.data[(size_t)pv * g_boundaryDistMap.width + pu];
        if (bd >= 9000.0f) {
            S.out_of_mask++;
            continue;
        }

        cloud->points.push_back(glm::vec3(x, y, z));
        cloud->boundaryDist.push_back(bd);

        if (useLabelMap)
            cloud->labels.push_back(
                g_targetLabelMap.data[(size_t)pv * g_targetLabelMap.width + pu]);
        if (useInstMap) {
            float idd = g_instrumentDistMap.data[
                (size_t)pv * g_instrumentDistMap.width + pu];
            cloud->instrumentDist.push_back(idd);
        }
        if (hasNormals) {
            cloud->normals.push_back(glm::vec3(
                mesh.mNormals[i * 3 + 0],
                mesh.mNormals[i * 3 + 1],
                mesh.mNormals[i * 3 + 2]));
        }
        S.kept++;
    }

    cloud->colors.resize(cloud->points.size(), glm::vec3(0.0f, 1.0f, 0.0f));

    std::cout << "[extractTargetFromOBJ] kept=" << S.kept
              << "  z_filtered=" << S.z_filtered
              << "  out_of_frame=" << S.out_of_frame
              << "  out_of_mask=" << S.out_of_mask
              << "  (total=" << nV
              << ", normals=" << (hasNormals ? "YES" : "NO")
              << ", instDist=" << (useInstMap ? "YES" : "NO")
              << ", labels=" << (useLabelMap ? "YES" : "NO")
              << ")" << std::endl;

    if (outStats) *outStats = S;
    return cloud;
}

inline glm::vec3 computeMeshCenter(const mCutMesh& mesh) {
    if (mesh.mVertices.empty()) return glm::vec3(0.0f);
    glm::vec3 mn( 1e30f,  1e30f,  1e30f);
    glm::vec3 mx(-1e30f, -1e30f, -1e30f);
    for (size_t i = 0; i < mesh.mVertices.size(); i += 3) {
        glm::vec3 v(mesh.mVertices[i], mesh.mVertices[i+1], mesh.mVertices[i+2]);
        mn = glm::min(mn, v);
        mx = glm::max(mx, v);
    }
    return (mn + mx) * 0.5f;
}

inline float computeMeshDiag(const mCutMesh& mesh) {
    if (mesh.mVertices.empty()) return 0.0f;
    glm::vec3 mn(FLT_MAX), mx(-FLT_MAX);
    for (size_t i = 0; i + 2 < mesh.mVertices.size(); i += 3) {
        glm::vec3 v(mesh.mVertices[i], mesh.mVertices[i+1], mesh.mVertices[i+2]);
        mn = glm::min(mn, v);
        mx = glm::max(mx, v);
    }
    return glm::length(mx - mn);
}

inline glm::mat4 prealignSourceToTarget(
    const std::vector<mCutMesh*>& sources,
    const mCutMesh& target,
    float minScaleChange = 0.02f)
{
    if (sources.empty() || !sources[0] || target.mVertices.empty())
        return glm::mat4(1.0f);

    mCutMesh* ref = nullptr;
    for (auto* m : sources) {
        if (m && !m->mVertices.empty()) { ref = m; break; }
    }
    if (!ref) return glm::mat4(1.0f);

    float srcDiag = computeMeshDiag(*ref);
    float tgtDiag = computeMeshDiag(target);
    if (srcDiag < 1e-6f || tgtDiag < 1e-6f) {
        std::cout << "[prealignSourceToTarget] degenerate diagonal, skipping"
                  << std::endl;
        return glm::mat4(1.0f);
    }

    float s = tgtDiag / srcDiag;
    if (std::abs(s - 1.0f) < minScaleChange) {

        s = 1.0f;
    }

    glm::vec3 srcCenter(0.0f);
    int validCount = 0;
    for (auto* m : sources) {
        if (m && !m->mVertices.empty()) {
            srcCenter += computeMeshCenter(*m);
            validCount++;
        }
    }
    if (validCount == 0) return glm::mat4(1.0f);
    srcCenter /= (float)validCount;

    glm::vec3 tgtCenter = computeMeshCenter(target);

    glm::mat4 T(1.0f);
    T = glm::translate(T, tgtCenter);
    T = glm::scale(T, glm::vec3(s));
    T = glm::translate(T, -srcCenter);

    for (auto* m : sources) {
        if (!m) continue;
        for (size_t i = 0; i + 2 < m->mVertices.size(); i += 3) {
            glm::vec4 p(m->mVertices[i], m->mVertices[i+1], m->mVertices[i+2], 1.0f);
            p = T * p;
            m->mVertices[i]   = p.x;
            m->mVertices[i+1] = p.y;
            m->mVertices[i+2] = p.z;
        }

    }

    std::cout << "[prealignSourceToTarget] s=" << s
              << "  (srcDiag=" << srcDiag << " -> tgtDiag=" << tgtDiag << ")"
              << "  srcCenter=(" << srcCenter.x << "," << srcCenter.y << "," << srcCenter.z << ")"
              << " tgtCenter=(" << tgtCenter.x << "," << tgtCenter.y << "," << tgtCenter.z << ")"
              << std::endl;
    return T;
}

inline void mirrorMeshAndCloudX(mCutMesh& mesh, PointCloud& cloud) {

    for (size_t i = 0; i < mesh.mVertices.size(); i += 3) {
        mesh.mVertices[i] = -mesh.mVertices[i];
    }

    for (size_t i = 0; i < mesh.mNormals.size(); i += 3) {
        mesh.mNormals[i] = -mesh.mNormals[i];
    }

    for (size_t i = 0; i + 2 < mesh.mIndices.size(); i += 3) {
        std::swap(mesh.mIndices[i + 1], mesh.mIndices[i + 2]);
    }

    for (auto& p : cloud.points)  p.x = -p.x;
    for (auto& n : cloud.normals) n.x = -n.x;

    std::cout << "[mirrorMeshAndCloudX] flipped X axis"
              << " (mesh verts=" << (mesh.mVertices.size() / 3)
              << ", tris=" << (mesh.mIndices.size() / 3)
              << ", cloud points=" << cloud.points.size() << ")" << std::endl;
}

}
