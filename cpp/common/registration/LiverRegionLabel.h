#pragma once
#ifndef LIVER_REGION_LABEL_H
#define LIVER_REGION_LABEL_H

#include <vector>
#include <set>
#include <utility>
#include <cmath>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <cstdint>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <Eigen/Dense>

#include "mCutMesh.h"
#include "RegistrationCore.h"

namespace LiverRegionLabel {

enum Label : uint8_t {
    ANTERIOR_CORE = 0,
    POSTERIOR     = 1,
    RIM           = 2,
};

struct Result {
    std::vector<uint8_t> labels;
    glm::vec3            view_axis;
    glm::vec3            bbox_center;
    float                bbox_diag = 0.0f;
    float                mean_edge_length = 0.0f;
    int                  n_rings = 0;
    int                  n_anterior = 0;
    int                  n_rim = 0;
    int                  n_posterior = 0;
    bool                 swapped = false;

    std::vector<float>   signed_H_smoothed;

    bool valid() const { return !labels.empty(); }
};

inline glm::vec3 fetchVertex(const mCutMesh& m, size_t i) {
    return glm::vec3(m.mVertices[i*3], m.mVertices[i*3+1], m.mVertices[i*3+2]);
}

inline std::vector<std::pair<int,int>> buildUniqueEdges(const mCutMesh& mesh) {
    std::set<std::pair<int,int>> es;
    const size_t nF = mesh.mIndices.size() / 3;
    for (size_t f = 0; f < nF; f++) {
        int v[3] = { (int)mesh.mIndices[f*3],
                    (int)mesh.mIndices[f*3+1],
                    (int)mesh.mIndices[f*3+2] };
        for (int e = 0; e < 3; e++) {
            int a = v[e], b = v[(e+1)%3];
            if (a > b) std::swap(a, b);
            es.insert({a, b});
        }
    }
    return std::vector<std::pair<int,int>>(es.begin(), es.end());
}

inline glm::vec3 computeViewAxisPCA(const mCutMesh& mesh,
                                    glm::vec3* out_mean = nullptr,
                                    Eigen::Vector3d* out_eigvals = nullptr)
{
    const size_t n = mesh.mVertices.size() / 3;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < n; i++) {
        mean += Eigen::Vector3d(mesh.mVertices[i*3],
                                mesh.mVertices[i*3+1],
                                mesh.mVertices[i*3+2]);
    }
    mean /= double(n);

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < n; i++) {
        Eigen::Vector3d v(mesh.mVertices[i*3],
                          mesh.mVertices[i*3+1],
                          mesh.mVertices[i*3+2]);
        Eigen::Vector3d d = v - mean;
        cov += d * d.transpose();
    }
    cov /= double(std::max<size_t>(n - 1, 1));

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
    Eigen::Vector3d evals = eig.eigenvalues();
    Eigen::Vector3d v0    = eig.eigenvectors().col(0);
    v0.normalize();

    if (out_mean)    *out_mean = glm::vec3(mean.x(), mean.y(), mean.z());
    if (out_eigvals) *out_eigvals = evals;
    return glm::vec3(v0.x(), v0.y(), v0.z());
}

inline void raycastVisibilityBVH(
    const mCutMesh& mesh,
    const Reg3D::BVHTree& bvh,
    const glm::vec3& cam_pos,
    float diag,
    std::vector<uint8_t>& visible)
{
    const int n = (int)(mesh.mVertices.size() / 3);
    visible.assign(n, 0);
    const float tol = 1e-3f * diag;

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
            glm::vec3 v(mesh.mVertices[i*3],
                        mesh.mVertices[i*3+1],
                        mesh.mVertices[i*3+2]);
            glm::vec3 dvec = v - cam_pos;
            float    dist  = glm::length(dvec);
            if (dist < 1e-9f) { visible[i] = 1; continue; }
            glm::vec3 dir = dvec / dist;

            float closestHit = FLT_MAX;
            bvhStack.clear();
            bvhStack.push_back(0);
            while (!bvhStack.empty()) {
                int nodeIdx = bvhStack.back();
                bvhStack.pop_back();
                const Reg3D::BVHNode& node = bvh.nodes[nodeIdx];
                if (!node.bbox.intersectRay(cam_pos, dir)) continue;
                if (node.isLeaf()) {
                    for (int ti = 0; ti < node.triangleCount; ti++) {
                        const Reg3D::Triangle& tri =
                            bvh.triangles[node.triangleStart + ti];
                        glm::vec3 e1 = tri.v1 - tri.v0;
                        glm::vec3 e2 = tri.v2 - tri.v0;
                        glm::vec3 h  = glm::cross(dir, e2);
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
                        if (t > 1e-4f && t < closestHit) closestHit = t;
                    }
                } else {
                    if (node.leftChild  >= 0) bvhStack.push_back(node.leftChild);
                    if (node.rightChild >= 0) bvhStack.push_back(node.rightChild);
                }
            }

            visible[i] = (closestHit >= dist - tol) ? 1 : 0;
        }
    }
}

inline float meanEdgeLength(const mCutMesh& mesh,
                            const std::vector<std::pair<int,int>>& edges)
{
    if (edges.empty()) return 1.0f;
    double sum = 0.0;
    for (const auto& e : edges) {
        glm::vec3 a = fetchVertex(mesh, e.first);
        glm::vec3 b = fetchVertex(mesh, e.second);
        sum += glm::length(a - b);
    }
    return float(sum / edges.size());
}

inline void bfsDilateRim(std::vector<uint8_t>& labels,
                         const std::vector<std::pair<int,int>>& edges,
                         int n_rings)
{
    const int n = (int)labels.size();

    std::vector<int> deg(n, 0);
    for (const auto& e : edges) { deg[e.first]++; deg[e.second]++; }
    std::vector<int> off(n+1, 0);
    for (int i = 0; i < n; i++) off[i+1] = off[i] + deg[i];
    std::vector<int> ne(off[n], 0);
    std::vector<int> cur(n, 0);
    for (const auto& e : edges) {
        int a = e.first, b = e.second;
        ne[off[a] + cur[a]++] = b;
        ne[off[b] + cur[b]++] = a;
    }

    std::vector<uint8_t> frontier(n, 0);
    for (int i = 0; i < n; i++) {
        frontier[i] = (labels[i] == ANTERIOR_CORE) ? 1 : 0;
    }

    for (int r = 0; r < n_rings; r++) {
        std::vector<int> newly;
        newly.reserve(1024);
        for (int i = 0; i < n; i++) {
            if (!frontier[i]) continue;
            for (int k = off[i]; k < off[i+1]; k++) {
                int j = ne[k];
                if (labels[j] == POSTERIOR) {
                    labels[j] = RIM;
                    newly.push_back(j);
                }
            }
        }
        if (newly.empty()) break;
        std::fill(frontier.begin(), frontier.end(), 0);
        for (int j : newly) frontier[j] = 1;
    }
}

inline void buildCSRAdjacency(int n,
                              const std::vector<std::pair<int,int>>& edges,
                              std::vector<int>& off,
                              std::vector<int>& ne)
{
    std::vector<int> deg(n, 0);
    for (const auto& e : edges) { deg[e.first]++; deg[e.second]++; }
    off.assign(n + 1, 0);
    for (int i = 0; i < n; i++) off[i + 1] = off[i] + deg[i];
    ne.assign(off[n], 0);
    std::vector<int> cur(n, 0);
    for (const auto& e : edges) {
        int a = e.first, b = e.second;
        ne[off[a] + cur[a]++] = b;
        ne[off[b] + cur[b]++] = a;
    }
}

inline void cleanupRimCC(std::vector<uint8_t>& labels,
                         const std::vector<int>& off,
                         const std::vector<int>& ne,
                         int& n_to_anterior_out,
                         int& n_to_posterior_out,
                         int& n_cc_out,
                         int& largest_cc_size_out)
{
    const int n = (int)labels.size();
    n_to_anterior_out  = 0;
    n_to_posterior_out = 0;
    n_cc_out           = 0;
    largest_cc_size_out = 0;

    std::vector<int> cc(n, -1);
    std::vector<int> cc_size;
    std::vector<int> stack; stack.reserve(1024);
    int next_cc = 0;
    for (int s = 0; s < n; s++) {
        if (labels[s] != RIM || cc[s] != -1) continue;
        cc[s] = next_cc;
        stack.clear();
        stack.push_back(s);
        int sz = 0;
        while (!stack.empty()) {
            int u = stack.back(); stack.pop_back();
            sz++;
            for (int k = off[u]; k < off[u + 1]; k++) {
                int v = ne[k];
                if (labels[v] == RIM && cc[v] == -1) {
                    cc[v] = next_cc;
                    stack.push_back(v);
                }
            }
        }
        cc_size.push_back(sz);
        next_cc++;
    }
    n_cc_out = next_cc;
    if (next_cc == 0) return;

    int largest_cc = 0;
    for (int c = 1; c < next_cc; c++) {
        if (cc_size[c] > cc_size[largest_cc]) largest_cc = c;
    }
    largest_cc_size_out = cc_size[largest_cc];

    std::vector<std::vector<int>> cc_members(next_cc);
    for (int c = 0; c < next_cc; c++) cc_members[c].reserve(cc_size[c]);
    for (int i = 0; i < n; i++) {
        if (cc[i] >= 0) cc_members[cc[i]].push_back(i);
    }

    for (int c = 0; c < next_cc; c++) {
        if (c == largest_cc) continue;

        int n_ant = 0, n_post = 0;
        for (int u : cc_members[c]) {
            for (int k = off[u]; k < off[u + 1]; k++) {
                int v = ne[k];
                if (cc[v] == c) continue;
                if (labels[v] == ANTERIOR_CORE) n_ant++;
                else if (labels[v] == POSTERIOR) n_post++;

            }
        }

        uint8_t new_label = (n_ant > n_post) ? ANTERIOR_CORE : POSTERIOR;
        for (int u : cc_members[c]) labels[u] = new_label;
        if (new_label == ANTERIOR_CORE) n_to_anterior_out  += (int)cc_members[c].size();
        else                            n_to_posterior_out += (int)cc_members[c].size();
    }
}

inline Result labelVertices(const mCutMesh& mesh,
                            float target_rim_mm    = 8.0f,
                            int   smooth_iters     = 40,
                            float original_diag_mm = 0.0f)
{
    auto t0 = std::chrono::steady_clock::now();
    Result R;
    (void)smooth_iters;

    const int nV = (int)(mesh.mVertices.size() / 3);
    if (nV < 3 || mesh.mIndices.size() < 3) {
        std::cerr << "[Region] empty or invalid mesh (V=" << nV
                  << ", I=" << mesh.mIndices.size() << ")\n";
        return R;
    }

    glm::vec3 mn(FLT_MAX), mx(-FLT_MAX);
    for (int i = 0; i < nV; i++) {
        glm::vec3 v = fetchVertex(mesh, i);
        mn = glm::min(mn, v); mx = glm::max(mx, v);
    }
    R.bbox_center = 0.5f * (mn + mx);
    R.bbox_diag   = glm::length(mx - mn);

    glm::vec3 mean_xyz;
    Eigen::Vector3d evals;
    R.view_axis = computeViewAxisPCA(mesh, &mean_xyz, &evals);
    std::cout << "[Region] V=" << nV
              << "  diag=" << R.bbox_diag
              << "  PCA eigvals=(" << evals(0)
              << ", " << evals(1)
              << ", " << evals(2) << ")\n"
              << "         view_axis=("
              << R.view_axis.x << ", "
              << R.view_axis.y << ", "
              << R.view_axis.z << ")\n";

    auto t_bvh0 = std::chrono::steady_clock::now();
    Reg3D::BVHTree bvh;
    bvh.build(mesh.mVertices, mesh.mIndices);
    auto t_bvh1 = std::chrono::steady_clock::now();
    double ms_bvh =
        std::chrono::duration<double, std::milli>(t_bvh1 - t_bvh0).count();

    glm::vec3 cam_a = R.bbox_center - R.view_axis * (R.bbox_diag * 5.0f);
    glm::vec3 cam_b = R.bbox_center + R.view_axis * (R.bbox_diag * 5.0f);

    auto t_ray0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> vis_a, vis_b;
    raycastVisibilityBVH(mesh, bvh, cam_a, R.bbox_diag, vis_a);
    raycastVisibilityBVH(mesh, bvh, cam_b, R.bbox_diag, vis_b);
    auto t_ray1 = std::chrono::steady_clock::now();
    double ms_ray =
        std::chrono::duration<double, std::milli>(t_ray1 - t_ray0).count();

    int n_a = 0, n_b = 0;
    for (int i = 0; i < nV; i++) { if (vis_a[i]) n_a++; if (vis_b[i]) n_b++; }
    std::cout << "[Region] visible from +d: " << n_a
              << "  from -d: " << n_b
              << "  (BVH build " << ms_bvh
              << " ms, raycast x2 " << ms_ray << " ms)\n";

    auto t_e0 = std::chrono::steady_clock::now();
    auto edges = buildUniqueEdges(mesh);
    R.mean_edge_length = meanEdgeLength(mesh, edges);
    auto t_e1 = std::chrono::steady_clock::now();
    double ms_e =
        std::chrono::duration<double, std::milli>(t_e1 - t_e0).count();

    glm::vec3 nei_sum(0.0f);
    int       n_nei = 0;
    for (int i = 0; i < nV; i++) {
        if (!vis_a[i] && !vis_b[i]) {
            nei_sum += fetchVertex(mesh, i);
            n_nei++;
        }
    }
    bool do_swap = false;
    if (n_nei >= 5) {
        glm::vec3 nei_centroid = nei_sum / float(n_nei);
        float proj = glm::dot(nei_centroid - R.bbox_center, R.view_axis);
        std::cout << "[Region] nei concavity-floor: " << n_nei
                  << " vertices, centroid_proj_along_d = "
                  << (proj >= 0.0f ? "+" : "") << proj << "\n";
        do_swap = (proj > 0.0f);
        if (do_swap) {
            std::cout << "[Region] swapped: anterior = -d side  "
                         "(nei centroid on +d side => +d is posterior)\n";
        } else {
            std::cout << "[Region] kept:    anterior = +d side  "
                         "(nei centroid on -d side => -d is posterior)\n";
        }
    } else {

        const auto& nrm = mesh.mNormals;
        bool have_normals = (nrm.size() == mesh.mVertices.size()
                             && nrm.size() >= 3);
        double sumA = 0.0, sumB = 0.0;
        int    cA = 0,    cB = 0;
        if (have_normals) {
            for (int i = 0; i < nV; i++) {
                glm::vec3 n(nrm[i*3], nrm[i*3+1], nrm[i*3+2]);
                float dotabs = std::fabs(glm::dot(n, R.view_axis));
                if (vis_a[i]) { sumA += dotabs; cA++; }
                if (vis_b[i]) { sumB += dotabs; cB++; }
            }
        }
        float sa = (cA > 0) ? float(sumA / cA) : 0.0f;
        float sb = (cB > 0) ? float(sumB / cB) : 0.0f;
        std::cout << "[Region] nei too small (" << n_nei
                  << "); fallback |n.d|: +d=" << sa
                  << " -d=" << sb << "\n";
        do_swap = (sa < sb);
        std::cout << "[Region] " << (do_swap ? "swapped" : "kept   ")
                  << ": anterior = " << (do_swap ? "-d" : "+d")
                  << " side  (fallback)\n";
    }
    if (do_swap) {
        std::swap(vis_a, vis_b);
        R.view_axis = -R.view_axis;
        R.swapped = true;
    }

    R.labels.assign(nV, POSTERIOR);
    for (int i = 0; i < nV; i++) {
        if (vis_a[i]) R.labels[i] = ANTERIOR_CORE;
    }

    float scale_used;
    float target_in_mesh;
    if (original_diag_mm > 1e-6f && R.bbox_diag > 1e-9f) {
        scale_used     = R.bbox_diag / original_diag_mm;
        target_in_mesh = target_rim_mm * scale_used;
        std::cout << "[Region] scale: bboxDiag=" << R.bbox_diag
                  << "  origCTDiag(mm)=" << original_diag_mm
                  << "  -> units/mm=" << scale_used << "\n";
    } else {
        scale_used     = 1.0f;
        target_in_mesh = target_rim_mm;
        std::cout << "[Region] no original-diag info -- assuming mesh in mm "
                  << "(units/mm=1.0)\n";
    }
    R.n_rings = std::max(1,
                         (int)std::round(target_in_mesh /
                                          std::max(R.mean_edge_length, 1e-6f)));
    std::cout << "[Region] mean_edge=" << R.mean_edge_length
              << " (mesh-units)  target_in_mesh=" << target_in_mesh
              << "  n_rings=" << R.n_rings
              << "  (target " << target_rim_mm << " mm)\n";

    auto t_bfs0 = std::chrono::steady_clock::now();
    bfsDilateRim(R.labels, edges, R.n_rings);
    auto t_bfs1 = std::chrono::steady_clock::now();
    double ms_bfs =
        std::chrono::duration<double, std::milli>(t_bfs1 - t_bfs0).count();

    auto t_cc0 = std::chrono::steady_clock::now();
    std::vector<int> off, ne;
    buildCSRAdjacency(nV, edges, off, ne);
    int n_to_ant = 0, n_to_post = 0, n_cc = 0, largest_cc_size = 0;
    cleanupRimCC(R.labels, off, ne,
                 n_to_ant, n_to_post, n_cc, largest_cc_size);
    auto t_cc1 = std::chrono::steady_clock::now();
    double ms_cc =
        std::chrono::duration<double, std::milli>(t_cc1 - t_cc0).count();
    if (n_cc > 0) {
        std::cout << "[Region] rim CCs: " << n_cc
                  << "  largest=" << largest_cc_size << "\n";
        if (n_to_ant || n_to_post) {
            std::cout << "[Region] rim cleanup: kept largest CC ("
                      << largest_cc_size << " v); merged "
                      << n_to_ant << " into anterior, "
                      << n_to_post << " back to posterior\n";
        }
    }

    R.n_anterior = R.n_rim = R.n_posterior = 0;
    for (int i = 0; i < nV; i++) {
        if      (R.labels[i] == ANTERIOR_CORE) R.n_anterior++;
        else if (R.labels[i] == RIM)           R.n_rim++;
        else                                    R.n_posterior++;
    }

    R.signed_H_smoothed.clear();

    auto t1 = std::chrono::steady_clock::now();
    double ms_total =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "[Region] core=" << R.n_anterior
              << "  rim=" << R.n_rim
              << "  post=" << R.n_posterior
              << "  (rim/core="
              << (100.0f * R.n_rim / std::max(R.n_anterior, 1)) << "%)\n";
    std::cout << "[Region] timing: BVH=" << ms_bvh
              << " raycast=" << ms_ray
              << " edges=" << ms_e
              << " bfs=" << ms_bfs
              << " cc=" << ms_cc
              << " TOTAL=" << ms_total << " ms\n";

    return R;
}

}

#endif
