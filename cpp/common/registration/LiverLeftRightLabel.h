#pragma once
#ifndef LIVER_LEFT_RIGHT_LABEL_H
#define LIVER_LEFT_RIGHT_LABEL_H

#include <vector>
#include <cmath>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cfloat>
#include <cstdio>
#include <string>

#include <glm/glm.hpp>
#include <Eigen/Dense>

#include "mCutMesh.h"
#include "RegistrationCore.h"
#include "LiverRegionLabel.h"

namespace LiverLeftRightLabel {

enum Label : uint8_t {
    PURE_RIGHT = 0,
    PURE_LEFT  = 1,
    BOUNDARY   = 2,
};

struct EclipseInfo {
    int   n_vis_pos = 0,   n_vis_neg = 0;
    float a_vis_pos = 0.0f, a_vis_neg = 0.0f;
    float lean_area = 0.0f;
    bool  sign_eclipse_n = false;
    bool  sign_eclipse_a = false;
    bool  sign_area      = false;
    bool  decisive       = false;
    bool  flipped_manual = false;
};

struct Result {
    std::vector<uint8_t> labels;
    glm::vec3            d_lr;
    glm::vec3            bbox_center;
    float                bbox_diag = 0.0f;
    float                p_thr_pure = 0.0f;
    float                p_thr_full = 0.0f;
    EclipseInfo          eclipse;
    int                  n_pure_right = 0;
    int                  n_boundary   = 0;
    int                  n_pure_left  = 0;

    int                  lr_axis_idx = -1;
    float                ext_mid     = 0.0f;
    float                ext_max     = 0.0f;

    bool valid() const { return !labels.empty(); }
};

inline void computeAllPCAAxes(const mCutMesh& mesh,
                              glm::vec3 axes[3],
                              Eigen::Vector3d& evals,
                              glm::vec3& mean_out)
{
    const size_t n = mesh.mVertices.size() / 3;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < n; i++) {
        mean += Eigen::Vector3d(mesh.mVertices[i*3],
                                mesh.mVertices[i*3+1],
                                mesh.mVertices[i*3+2]);
    }
    mean /= double(std::max<size_t>(n, 1));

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
    evals = eig.eigenvalues();
    for (int k = 0; k < 3; k++) {
        Eigen::Vector3d v = eig.eigenvectors().col(k).normalized();
        axes[k] = glm::vec3(float(v.x()), float(v.y()), float(v.z()));
    }
    mean_out = glm::vec3(float(mean.x()), float(mean.y()), float(mean.z()));
}

inline glm::vec3 pickLRAxis(const mCutMesh& mesh,
                            const glm::vec3 axes[3],
                            float& out_ext_mid,
                            float& out_ext_max,
                            int&   out_chosen_idx  )
{
    const size_t n = mesh.mVertices.size() / 3;
    float pmin1 =  FLT_MAX, pmax1 = -FLT_MAX;
    float pmin2 =  FLT_MAX, pmax2 = -FLT_MAX;
    for (size_t i = 0; i < n; i++) {
        glm::vec3 v(mesh.mVertices[i*3],
                    mesh.mVertices[i*3+1],
                    mesh.mVertices[i*3+2]);
        float p1 = glm::dot(v, axes[1]);
        float p2 = glm::dot(v, axes[2]);
        if (p1 < pmin1) pmin1 = p1;
        if (p1 > pmax1) pmax1 = p1;
        if (p2 < pmin2) pmin2 = p2;
        if (p2 > pmax2) pmax2 = p2;
    }
    out_ext_mid = pmax1 - pmin1;
    out_ext_max = pmax2 - pmin2;
    if (out_ext_max >= out_ext_mid) {
        out_chosen_idx = 2;
        return axes[2];
    } else {
        out_chosen_idx = 1;
        return axes[1];
    }
}

inline float faceAreaSum(const mCutMesh& mesh,
                         const std::vector<uint8_t>& vmask)
{
    float total = 0.0f;
    const size_t nT = mesh.mIndices.size() / 3;
    for (size_t f = 0; f < nT; f++) {
        GLuint i0 = mesh.mIndices[f*3];
        GLuint i1 = mesh.mIndices[f*3+1];
        GLuint i2 = mesh.mIndices[f*3+2];
        if (!vmask[i0] || !vmask[i1] || !vmask[i2]) continue;
        glm::vec3 v0(mesh.mVertices[i0*3], mesh.mVertices[i0*3+1], mesh.mVertices[i0*3+2]);
        glm::vec3 v1(mesh.mVertices[i1*3], mesh.mVertices[i1*3+1], mesh.mVertices[i1*3+2]);
        glm::vec3 v2(mesh.mVertices[i2*3], mesh.mVertices[i2*3+1], mesh.mVertices[i2*3+2]);
        total += 0.5f * glm::length(glm::cross(v1 - v0, v2 - v0));
    }
    return total;
}

inline float totalFaceArea(const mCutMesh& mesh) {
    float total = 0.0f;
    const size_t nT = mesh.mIndices.size() / 3;
    for (size_t f = 0; f < nT; f++) {
        GLuint i0 = mesh.mIndices[f*3];
        GLuint i1 = mesh.mIndices[f*3+1];
        GLuint i2 = mesh.mIndices[f*3+2];
        glm::vec3 v0(mesh.mVertices[i0*3], mesh.mVertices[i0*3+1], mesh.mVertices[i0*3+2]);
        glm::vec3 v1(mesh.mVertices[i1*3], mesh.mVertices[i1*3+1], mesh.mVertices[i1*3+2]);
        glm::vec3 v2(mesh.mVertices[i2*3], mesh.mVertices[i2*3+1], mesh.mVertices[i2*3+2]);
        total += 0.5f * glm::length(glm::cross(v1 - v0, v2 - v0));
    }
    return total;
}

inline void eclipseSignal(const mCutMesh& mesh,
                          const Reg3D::BVHTree& bvh,
                          const glm::vec3& d,
                          const glm::vec3& bbox_center,
                          float diag,
                          int& n_visible,
                          float& a_visible)
{
    glm::vec3 cam = bbox_center + d * (diag * 5.0f);
    std::vector<uint8_t> visible;
    LiverRegionLabel::raycastVisibilityBVH(mesh, bvh, cam, diag, visible);
    n_visible = 0;
    for (uint8_t b : visible) if (b) n_visible++;
    a_visible = faceAreaSum(mesh, visible);
}

inline bool decideLRSign(const mCutMesh& mesh,
                         const Reg3D::BVHTree& bvh,
                         const glm::vec3& d_lr_in,
                         const glm::vec3& bbox_center,
                         float diag,
                         EclipseInfo& info_out)
{
    int   n_pos = 0, n_neg = 0;
    float a_pos = 0.0f, a_neg = 0.0f;
    eclipseSignal(mesh, bvh,  d_lr_in, bbox_center, diag, n_pos, a_pos);
    eclipseSignal(mesh, bvh, -d_lr_in, bbox_center, diag, n_neg, a_neg);

    info_out.n_vis_pos = n_pos;
    info_out.n_vis_neg = n_neg;
    info_out.a_vis_pos = a_pos;
    info_out.a_vis_neg = a_neg;
    info_out.sign_eclipse_n = (n_pos < n_neg);
    info_out.sign_eclipse_a = (a_pos < a_neg);

    float a_avg = 0.5f * (a_pos + a_neg);
    info_out.decisive = std::fabs(a_pos - a_neg) >= 0.02f * std::max(a_avg, 1e-9f);

    Eigen::Vector3d a_centroid = Eigen::Vector3d::Zero();
    double a_total_d = 0.0;
    const size_t nT = mesh.mIndices.size() / 3;
    for (size_t f = 0; f < nT; f++) {
        GLuint i0 = mesh.mIndices[f*3];
        GLuint i1 = mesh.mIndices[f*3+1];
        GLuint i2 = mesh.mIndices[f*3+2];
        glm::vec3 v0(mesh.mVertices[i0*3], mesh.mVertices[i0*3+1], mesh.mVertices[i0*3+2]);
        glm::vec3 v1(mesh.mVertices[i1*3], mesh.mVertices[i1*3+1], mesh.mVertices[i1*3+2]);
        glm::vec3 v2(mesh.mVertices[i2*3], mesh.mVertices[i2*3+1], mesh.mVertices[i2*3+2]);
        glm::vec3 fc = (v0 + v1 + v2) / 3.0f;
        float fa = 0.5f * glm::length(glm::cross(v1 - v0, v2 - v0));
        a_centroid.x() += double(fc.x) * double(fa);
        a_centroid.y() += double(fc.y) * double(fa);
        a_centroid.z() += double(fc.z) * double(fa);
        a_total_d += double(fa);
    }
    a_centroid /= std::max(a_total_d, 1e-12);
    glm::vec3 a_centroid_glm(float(a_centroid.x()),
                             float(a_centroid.y()),
                             float(a_centroid.z()));
    info_out.lean_area = glm::dot(a_centroid_glm - bbox_center, d_lr_in);
    info_out.sign_area = info_out.lean_area > 0.0f;

    return info_out.decisive ? info_out.sign_eclipse_a : info_out.sign_area;
}

inline Result labelVertices(const mCutMesh& mesh,
                            float right_pure_fraction = 0.60f,
                            float right_full_fraction = 0.70f,
                            bool  flip_manual = false)
{
    Result R;
    const int nV = (int)(mesh.mVertices.size() / 3);
    if (nV < 3 || mesh.mIndices.size() < 3) {
        std::cerr << "[LR] mesh empty (nV=" << nV
                  << ", nT=" << mesh.mIndices.size()/3 << ")\n";
        return R;
    }
    if (right_pure_fraction > right_full_fraction) {
        std::cerr << "[LR] right_pure_fraction (" << right_pure_fraction
                  << ") must be <= right_full_fraction ("
                  << right_full_fraction << ")\n";
        return R;
    }
    if (right_pure_fraction < 0.05f || right_pure_fraction > 0.95f ||
        right_full_fraction < 0.05f || right_full_fraction > 0.95f) {
        std::cerr << "[LR] fractions out of [0.05, 0.95] range\n";
        return R;
    }

    std::cout << "[LR] V=" << nV
              << "  F=" << (mesh.mIndices.size()/3) << std::endl;

    auto t0 = std::chrono::steady_clock::now();

    glm::vec3 mn( FLT_MAX,  FLT_MAX,  FLT_MAX);
    glm::vec3 mx(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (int i = 0; i < nV; i++) {
        glm::vec3 v = LiverRegionLabel::fetchVertex(mesh, i);
        mn = glm::min(mn, v);
        mx = glm::max(mx, v);
    }
    R.bbox_center = 0.5f * (mn + mx);
    R.bbox_diag   = glm::length(mx - mn);

    std::cout << "[LR] diag=" << R.bbox_diag << std::endl;

    glm::vec3 axes[3];
    Eigen::Vector3d evals;
    glm::vec3 mean_xyz;
    computeAllPCAAxes(mesh, axes, evals, mean_xyz);

    const glm::vec3& d_ap = axes[0];
    std::cout << "[LR] d_AP (smallest) = ["
              << d_ap.x << "  " << d_ap.y << "  " << d_ap.z << "]" << std::endl;

    int chosen = -1;
    glm::vec3 d_lr = pickLRAxis(mesh, axes, R.ext_mid, R.ext_max, chosen);
    R.lr_axis_idx = chosen;
    std::cout << "[LR] mid-extent = " << R.ext_mid
              << ", large-extent = " << R.ext_max
              << "  ->  d_LR = "
              << (chosen == 2 ? "largest-eigvec" : "mid-eigvec") << std::endl;
    std::cout << "[LR] d_LR (before sign) = ["
              << d_lr.x << "  " << d_lr.y << "  " << d_lr.z << "]" << std::endl;

    auto t_bvh0 = std::chrono::steady_clock::now();
    Reg3D::BVHTree bvh;
    bvh.build(mesh.mVertices, mesh.mIndices);
    auto t_bvh1 = std::chrono::steady_clock::now();
    double ms_bvh =
        std::chrono::duration<double, std::milli>(t_bvh1 - t_bvh0).count();
    std::cout << "[LR] BVH build: " << ms_bvh << " ms" << std::endl;

    auto t_ec0 = std::chrono::steady_clock::now();
    bool right_is_pos = decideLRSign(mesh, bvh, d_lr,
                                     R.bbox_center, R.bbox_diag, R.eclipse);
    auto t_ec1 = std::chrono::steady_clock::now();
    double ms_ec =
        std::chrono::duration<double, std::milli>(t_ec1 - t_ec0).count();

    if (flip_manual) {
        right_is_pos = !right_is_pos;
        R.eclipse.flipped_manual = true;
    }

    const auto& info = R.eclipse;
    int   n_diff = info.n_vis_pos - info.n_vis_neg;
    float a_diff = info.a_vis_pos - info.a_vis_neg;
    float n_avg  = 0.5f * float(info.n_vis_pos + info.n_vis_neg);
    float a_avg  = 0.5f * (info.a_vis_pos + info.a_vis_neg);
    std::cout << "[LR] sign signals along d_LR (positive = +d_LR is right):" << std::endl;
    std::cout << "[LR]   ECLIPSE (raycast):" << std::endl;
    std::cout << "[LR]     +d_LR cam: " << info.n_vis_pos
              << " visible verts, " << info.a_vis_pos << " visible area" << std::endl;
    std::cout << "[LR]     -d_LR cam: " << info.n_vis_neg
              << " visible verts, " << info.a_vis_neg << " visible area" << std::endl;
    std::cout << "[LR]     diff vert = " << (n_diff >= 0 ? "+" : "") << n_diff
              << " (" << (n_diff >= 0 ? "+" : "")
              << (100.0f * n_diff / std::max(n_avg, 1.0f)) << "%)"
              << "  diff area = " << (a_diff >= 0 ? "+" : "") << a_diff
              << " (" << (a_diff >= 0 ? "+" : "")
              << (100.0f * a_diff / std::max(a_avg, 1e-9f)) << "%)"
              << std::endl;
    const char* sgn_a = info.sign_eclipse_a ? "+d_LR" : "-d_LR";
    const char* sgn_n = info.sign_eclipse_n ? "+d_LR" : "-d_LR";
    std::cout << "[LR]     PRIMARY (area): " << sgn_a << " is RIGHT"
              << "  |  diag (verts): " << sgn_n << " is RIGHT"
              << "  |  decisive=" << (info.decisive ? "True" : "False")
              << std::endl;
    if (info.sign_eclipse_n != info.sign_eclipse_a) {
        std::cout << "[LR]     note: vert-count and area-rule DISAGREE -- "
                     "trusting AREA (vertex count is sampling-biased)."
                  << std::endl;
    }
    std::cout << "[LR]   area-centroid lean (informational): "
              << (info.lean_area >= 0 ? "+" : "") << info.lean_area
              << "  (" << (info.sign_area ? "+d_LR" : "-d_LR")
              << " is right by lean)" << std::endl;
    const char* primary = info.decisive
        ? "eclipse asymmetry (raycast, area-weighted)"
        : "area-centroid lean (fallback; eclipse signal too weak)";
    std::cout << "[LR]   -> primary = " << primary << std::endl;
    std::cout << "[LR]   -> +d_LR is "
              << (right_is_pos ? "RIGHT" : "LEFT") << std::endl;
    if (flip_manual) {
        std::cout << "[LR]   (flip_manual = TRUE, sign was inverted manually)"
                  << std::endl;
    }
    std::cout << "[LR] eclipse decision: " << ms_ec << " ms" << std::endl;

    if (!right_is_pos) d_lr = -d_lr;
    R.d_lr = d_lr;

    std::vector<float> vmass(nV, 0.0f);
    const size_t nT = mesh.mIndices.size() / 3;
    for (size_t f = 0; f < nT; f++) {
        GLuint i0 = mesh.mIndices[f*3];
        GLuint i1 = mesh.mIndices[f*3+1];
        GLuint i2 = mesh.mIndices[f*3+2];
        glm::vec3 v0(mesh.mVertices[i0*3], mesh.mVertices[i0*3+1], mesh.mVertices[i0*3+2]);
        glm::vec3 v1(mesh.mVertices[i1*3], mesh.mVertices[i1*3+1], mesh.mVertices[i1*3+2]);
        glm::vec3 v2(mesh.mVertices[i2*3], mesh.mVertices[i2*3+1], mesh.mVertices[i2*3+2]);
        float fa = 0.5f * glm::length(glm::cross(v1 - v0, v2 - v0));
        vmass[i0] += fa / 3.0f;
        vmass[i1] += fa / 3.0f;
        vmass[i2] += fa / 3.0f;
    }
    double total_mass_d = 0.0;
    for (float m : vmass) total_mass_d += double(m);
    float total_mass = float(total_mass_d);

    std::vector<float> p(nV);
    std::vector<int>   order(nV);
    for (int i = 0; i < nV; i++) {
        glm::vec3 v(mesh.mVertices[i*3],
                    mesh.mVertices[i*3+1],
                    mesh.mVertices[i*3+2]);
        p[i] = glm::dot(v, d_lr);
        order[i] = i;
    }
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return p[a] > p[b]; });

    float target_pure = right_pure_fraction * total_mass;
    float target_full = right_full_fraction * total_mass;
    int   cut_pure = nV - 1;
    int   cut_full = nV - 1;
    bool  found_pure = false, found_full = false;
    double cum_d = 0.0;
    for (int k = 0; k < nV; k++) {
        cum_d += double(vmass[order[k]]);
        if (!found_pure && float(cum_d) >= target_pure) {
            cut_pure = k;
            found_pure = true;
        }
        if (!found_full && float(cum_d) >= target_full) {
            cut_full = k;
            found_full = true;
            break;
        }
    }
    cut_pure = std::min(std::max(cut_pure, 0), nV - 1);
    cut_full = std::min(std::max(cut_full, 0), nV - 1);
    R.p_thr_pure = p[order[cut_pure]];
    R.p_thr_full = p[order[cut_full]];

    std::cout << "[LR] right_pure_fraction = " << right_pure_fraction
              << "  right_full_fraction = " << right_full_fraction << std::endl;
    std::cout << "[LR] thresholds along d_LR : "
              << "p_thr_pure = " << R.p_thr_pure
              << "  p_thr_full = " << R.p_thr_full
              << "  (boundary band = " << (R.p_thr_pure - R.p_thr_full) << ")"
              << std::endl;

    R.labels.assign(nV, PURE_LEFT);
    for (int i = 0; i < nV; i++) {
        if (p[i] >= R.p_thr_full) R.labels[i] = BOUNDARY;
        if (p[i] >= R.p_thr_pure) R.labels[i] = PURE_RIGHT;
    }

    R.n_pure_right = 0;
    R.n_boundary   = 0;
    R.n_pure_left  = 0;
    double mass_pure_R = 0.0, mass_bnd = 0.0, mass_pure_L = 0.0;
    for (int i = 0; i < nV; i++) {
        switch (R.labels[i]) {
            case PURE_RIGHT: R.n_pure_right++; mass_pure_R += vmass[i]; break;
            case BOUNDARY:   R.n_boundary++;   mass_bnd    += vmass[i]; break;
            default:         R.n_pure_left++;  mass_pure_L += vmass[i]; break;
        }
    }
    float a_pure_R = 0.0f, a_bnd = 0.0f, a_pure_L = 0.0f;
    {
        std::vector<uint8_t> m_r(nV, 0), m_b(nV, 0), m_l(nV, 0);
        for (int i = 0; i < nV; i++) {
            if (R.labels[i] == PURE_RIGHT) m_r[i] = 1;
            else if (R.labels[i] == BOUNDARY) m_b[i] = 1;
            else m_l[i] = 1;
        }
        a_pure_R = faceAreaSum(mesh, m_r);
        a_bnd    = faceAreaSum(mesh, m_b);
        a_pure_L = faceAreaSum(mesh, m_l);
    }
    float a_total = totalFaceArea(mesh);
    float a_extracted = a_pure_R + a_bnd + a_pure_L;
    float a_dropped = a_total - a_extracted;

    std::cout << "[LR] pure-R : boundary : pure-L  by vertex mass = "
              << (100.0 * mass_pure_R / std::max<double>(total_mass_d, 1e-12)) << " : "
              << (100.0 * mass_bnd    / std::max<double>(total_mass_d, 1e-12)) << " : "
              << (100.0 * mass_pure_L / std::max<double>(total_mass_d, 1e-12))
              << std::endl;
    std::cout << "[LR] pure-R : boundary : pure-L  by extracted face area = "
              << (100.0f * a_pure_R / std::max(a_extracted, 1e-9f)) << " : "
              << (100.0f * a_bnd    / std::max(a_extracted, 1e-9f)) << " : "
              << (100.0f * a_pure_L / std::max(a_extracted, 1e-9f))
              << std::endl;
    std::cout << "[LR] vertex counts: PURE_R=" << R.n_pure_right
              << "  BOUNDARY=" << R.n_boundary
              << "  PURE_L=" << R.n_pure_left
              << "  (total=" << nV << ")" << std::endl;
    std::cout << "[LR] boundary faces dropped: "
              << a_dropped << " ("
              << (100.0f * a_dropped / std::max(a_total, 1e-9f))
              << "% of total area)" << std::endl;

    auto t1 = std::chrono::steady_clock::now();
    double ms_total =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[LR] labelVertices done in " << ms_total << " ms"
              << std::endl;

    return R;
}

enum QuadrantMask : uint8_t {
    QUAD_NONE        = 0,
    QUAD_AR          = 1 << 0,
    QUAD_AL          = 1 << 1,
    QUAD_PR          = 1 << 2,
    QUAD_PL          = 1 << 3,
    QUAD_ALL         = 0x0F,
    QUAD_LEGACY_FULL = 0xFF,
};

inline std::vector<int> makeQuadrantSubsetIdx(
    const std::vector<uint8_t>& region_labels,
    const std::vector<uint8_t>& lr_labels,
    uint8_t                      quadrant_mask)
{
    if (region_labels.empty() || lr_labels.empty() ||
        region_labels.size() != lr_labels.size() ||
        (quadrant_mask & QUAD_ALL) == 0)
    {
        return {};
    }

    std::vector<int> out;
    out.reserve(region_labels.size());
    for (size_t i = 0; i < region_labels.size(); i++) {
        const uint8_t R = region_labels[i];
        const uint8_t L = lr_labels[i];

        const bool is_ant = (R == LiverRegionLabel::ANTERIOR_CORE) ||
                            (R == LiverRegionLabel::RIM);
        const bool is_pos = (R == LiverRegionLabel::POSTERIOR) ||
                            (R == LiverRegionLabel::RIM);
        const bool is_R   = (L == PURE_RIGHT) || (L == BOUNDARY);
        const bool is_L   = (L == PURE_LEFT)  || (L == BOUNDARY);

        bool hit = false;
        if ((quadrant_mask & QUAD_AR) && is_ant && is_R) hit = true;
        if ((quadrant_mask & QUAD_AL) && is_ant && is_L) hit = true;
        if ((quadrant_mask & QUAD_PR) && is_pos && is_R) hit = true;
        if ((quadrant_mask & QUAD_PL) && is_pos && is_L) hit = true;

        if (hit) out.push_back(static_cast<int>(i));
    }
    return out;
}

inline std::string quadrantMaskString(uint8_t mask)
{
    if (mask == QUAD_LEGACY_FULL) return "FULL";
    if (mask == QUAD_NONE)        return "Q:NONE";
    if (mask == QUAD_ALL)         return "Q:ALL";

    if (mask & ~QUAD_ALL) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "Q:?(0x%02X)", (unsigned)mask);
        return std::string(buf);
    }

    std::string s = "Q:";
    bool first = true;
    auto add = [&](const char* name) {
        if (!first) s += "+";
        s += name;
        first = false;
    };
    if (mask & QUAD_AR) add("AR");
    if (mask & QUAD_AL) add("AL");
    if (mask & QUAD_PR) add("PR");
    if (mask & QUAD_PL) add("PL");
    return s;
}

}

#endif
