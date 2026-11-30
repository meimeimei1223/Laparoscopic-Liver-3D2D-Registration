#pragma once

#include "engine/Types.h"

namespace cmdr {

using DepthBin = depthexport::DepthBin;
bool loadDepthMetricBin(const std::string& path, DepthBin& out);

bool loadMaskPng(const std::string& path, int& W, int& H, std::vector<uint8_t>& mask255);

bool parseDatasetK(const std::string& path, Intrinsics& K);

bool loadIntrinsicsTxt(const std::string& path, Intrinsics& K);

Mesh exportDepthToObjRoundtrip(const DepthBin& depth,
                               const std::vector<uint8_t>& mask255,
                               const Intrinsics& K,
                               const std::string& outObjPath,
                               const Config& cfg);

Mesh loadCanonicalObj(const std::string& objPath);

using CleanupStats = Reg3DCustom::CleanupStats;

CleanupStats meshCleanup(Mesh& screenMesh, const Config& cfg);

struct BoundaryMapStats {
    int width = 0, height = 0;
    int foregroundPixels = 0;
    int boundaryPixels   = 0;
    int occDropped       = 0;
    int holeFilled       = 0;
    bool keepLargestSkipped = true;
};

bool computeBoundaryMap(const std::string& maskPngPath, const Config& cfg, BoundaryMapStats* stats);

struct LabelMapStats {
    std::array<int, kNumClasses> counts{};
    int unlabeled = 0, coerced = 0;
};

bool loadLabelMap(const std::string& labelPngPath, LabelMapStats* stats);

using ExtractStats = Reg3DCustom::OBJExtractionStats;

std::shared_ptr<Cloud> extractTarget(Mesh& screenMesh, const Intrinsics& Kobj,
                                     const Config& cfg, ExtractStats* stats);

void mirrorX(Mesh& screenMesh, Cloud& cloud);

float sceneDiag(const Mesh& mirroredScreenMesh, const Config& cfg);

Aabb computeAabb(const std::vector<float>& verts);

void labelHistogram(const std::vector<uint8_t>& labels, std::array<int, kNumClasses>& counts, int& unlabeled);

bool loadOrgans(const std::string& modelDir, OrganSet& out, float& originalLiverDiagMm,
                std::string* err = nullptr, const std::vector<uint8_t>* labelsOverride = nullptr,
                const std::string& tumorOverride = std::string(), bool noTumor = false);

struct PrealignStats {
    float s = 0.0f, srcDiag = 0.0f, tgtDiag = 0.0f;
    Vec3  srcCenter = Vec3(0.0f), tgtCenter = Vec3(0.0f);
    Mat4  T = Mat4(1.0f);
};

Mat4 prealign(OrganSet& organs, const Mesh& mirroredScreenMesh, const Config& cfg, PrealignStats* stats);

OrganSnapshot snapshotOrgans(const OrganSet& organs);
void restoreOrgans(OrganSet& organs, const OrganSnapshot& snap);

GeometricLabels geometricLabels(const Mesh& prealignedLiver, float originalLiverDiagMm, const Config& cfg);

struct InitRotationResult {
    Vec3  centroid = Vec3(0.0f);
    Vec3  tPos     = Vec3(0.0f);
    float scale    = 1.0f;
    Aabb  rotatedAabb;
    Mat4  R        = Mat4(1.0f);
};

InitRotationResult applyInitRotationPreset(OrganSet& organs, const OrganSnapshot& initial,
                                           const GeometricLabels& labels, const Aabb& targetAabb,
                                           const Config& cfg);

struct VoxelSession {
    float                 voxelSize = 0.0f;
    std::vector<Vec3>     srcVoxel;
    std::vector<Vec3>     tgtVoxel;
    std::vector<int>      voxelToOrig;
    std::vector<uint8_t>  labSrcVoxel;
    std::vector<uint8_t>  labTgtVoxel;
    std::vector<int>      subsetIdxVoxel;

    int gateKeep = 0, gateDropUnlabelled = 0, gateDropNoSrcClass = 0;
    std::array<int, kNumClasses> srcHist{}, tgtHist{};
    int srcUnlabeled = 0, tgtUnlabeled = 0;
};

VoxelSession voxelizeSession(const std::vector<Vec3>& liverVerts,
                             const std::vector<Vec3>& targetPoints,
                             const std::vector<uint8_t>& liverLabels,
                             const std::vector<uint8_t>& targetLabels,
                             float sceneDiag, const Config& cfg);

std::vector<Vec3> toVec3(const std::vector<float>& flat);

struct SelfTestItem {
    std::string stage;
    std::string name;
    std::string ref, got;
    std::string tolerance;
    bool pass    = false;
    bool skipped = false;
};
struct SelfTestReport {
    std::vector<SelfTestItem> items;
    std::string error;
    int  failures() const;
    int  passes()   const;
    bool ok()       const { return error.empty() && failures() == 0; }
};

bool applyBatchLineToConfig(const std::string& refLogPath, Config& cfg, std::string* summary = nullptr);

}
