#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "AaaRayVis.h"

namespace cmdr {
namespace sil3d {

constexpr double kOutlineRimMmR = 30.0;
constexpr double kOutlineRimMmL = 5.0;
inline bool isBackRegion(uint8_t r) { return r >= 2 && r <= 5; }

inline uint8_t sideOfRegion(uint8_t r) { return (r == 1 || r == 4) ? 1 : 0; }

struct OutlineExcl {
    double rMm = kOutlineRimMmR, lMm = kOutlineRimMmL; bool back = true; bool hand = false;
    bool fov = false, d2 = false;
    int sideOnly = -1;

    bool ord = false; double ordStepPx = 5.0, ordTauPx = 100.0, zRef = 0.0;
    bool legacy() const { return rMm == lMm; }
    std::string tag() const;
    std::string text() const;
};

constexpr double kOutlineGapMm = 10.0;
constexpr double kOutlineNearMm = 1.0;

struct OutlineCam { double fx = 0, fy = 0, cx = 0, cy = 0; int W = 0, H = 0; double off = 0; };

struct OutlineModel {
    std::vector<double> V;
    std::vector<uint32_t> F;
    std::vector<float> Vf;
    aaa::BVHTree bvh;
    float diag = 0;
    OutlineCam cam;
    std::vector<std::array<double, 6>> rimSeg;
    std::vector<uint8_t> rimSide;
    std::vector<uint8_t> vExcl;
    std::vector<uint8_t> region;
    OutlineExcl ex;
    double segMm(size_t s) const { return rimSide[s] ? ex.lMm : ex.rMm; }
    std::vector<int> triRimStart, triRimList;
    bool ok = false; std::string err;
    void init(const std::vector<double>& V, const std::vector<uint32_t>& F, const OutlineCam& cam,
              const std::vector<std::array<double, 6>>& rimSeg, const std::vector<uint8_t>& rimSide, const std::vector<uint8_t>& vExcl,
              const std::vector<uint8_t>& region, const OutlineExcl& ex);
    bool nearRim(int tri, const double X[3]) const;
    uint8_t regionOf(int tri, const double X[3]) const;
};

enum OutlineStatus : uint8_t { OL_KEPT = 0, OL_RIM = 1, OL_HIDDEN = 2, OL_BACK = 3 };
struct OutlinePoint {
    int px = 0, py = 0, tri = -1;
    double b[3] = {0, 0, 0};
    double X[3] = {0, 0, 0};
    uint8_t status = OL_KEPT;
    uint8_t side = 0;
    float tHit = 0, dist = 0;
    int hitTri = -1;
};
struct OutlineStats {
    long liverPx = 0;
    long outerPx = 0;
    long borderDropped = 0;
    long holeBoundaryPx = 0;
    long rayHidden = 0;
    long rayOtherTri = 0;
    long rimExcluded = 0;
    long backExcluded = 0;
    int  backPolylines = 0;
    long vBackExcl = 0;
    long kept = 0;
    int  polylines = 0, rimPolylines = 0;
    int  segments = 0;
    int  gapBreaks = 0;
    int  trisSkippedBehind = 0;
    int  trisClipped = 0;
    int  joins = 0;
    int  closures = 0;
    int  singles = 0;
    long vUsed = 0, vUsedHidden = 0, vRimExcl = 0, vOverlap = 0;
    int  bx0 = 0, by0 = 0, bx1 = -1, by1 = -1;
};
struct OutlineResult {
    bool ok = false;
    OutlineStats st;
    std::vector<OutlinePoint> pts;
    std::vector<std::vector<int>> polylines;
    std::vector<std::vector<int>> rimPolylines;
    std::vector<std::vector<int>> backPolylines;
    std::vector<double> seg;
    std::vector<int> segPoly;
    std::vector<uint8_t> segSide;

    int zbX0 = 0, zbY0 = 0, zbW = 0, zbH = 0; std::vector<int> zbTri;

    std::vector<uint8_t> vUsed, vUsedHidden, vRimExcl;
    std::vector<uint8_t> vBackExcl;

    long sampleN = 0, sampleAgree = 0;
};

bool extractOutline(const OutlineModel& m, const double A[3][3], const double t[3], const double c[3], OutlineResult& out, bool detail);

}
}
