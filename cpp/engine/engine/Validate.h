#pragma once

#include "engine/Types.h"
#include "engine/Target.h"
#include "engine/Objective.h"
#include "engine/Driver.h"

namespace cmdr {

struct ValidateArgs {
    std::string patient;
    int         frame = 0;
    uint32_t    seed  = 20260420u;
    std::string scratchDir;
    std::string datasetDir;
    std::string refLog;
    std::string refStl;
    std::string outDir;
    Stage       until = Stage::E5;
    bool        useArchivedObj = true;
    bool        verbatimDriver = false;
    int         threads = 0;
    bool        e6 = false;
    int         e6Poses = 20;
    Config      cfg;
};

bool parseArgs(int argc, char** argv, ValidateArgs& out, std::string& err);

bool parseReferenceLog(const std::string& path, ReferenceLog& ref, std::string& err);

struct Prepared {

    Mesh                   screenMesh;
    CleanupStats           cleanup;
    BoundaryMapStats       boundary;
    LabelMapStats          labelMap;
    ExtractStats           extract;
    std::shared_ptr<Cloud> target;
    Intrinsics             Kobj, Kdataset;
    float                  sceneDiag = 0.0f;
    Aabb                   targetAabb;

    OrganSet               organs;
    float                  originalLiverDiagMm = 0.0f;
    PrealignStats          prealign;
    OrganSnapshot          initialSnapshot;
    GeometricLabels        labels;
    InitRotationResult     initRot;
    SceneScale             scale;
};

bool prepare(const ValidateArgs& a, Prepared& p, std::string& err);

bool evaluateE0 (const Prepared& p, const ReferenceLog& ref, ValidationReport& rep);
bool evaluateE1 (const Prepared& p, const ReferenceLog& ref, ValidationReport& rep);
bool evaluateE1p(const Prepared& p, const ReferenceLog& ref, ValidationReport& rep);
bool evaluateE5 (const std::vector<BestLine>& traj, const ExportStats& exp,
                 const ReferenceLog& ref, ValidationReport& rep);


bool nearAbs(float ref, float got, float tol);
bool nearRel(float ref, float got, float tol);
std::string fmtF(float v, int prec = 7);
std::string fmtV(const Vec3& v, int prec = 5);

}

namespace cmdr {

bool readBinaryStl(const std::string& path, std::vector<float>& tris, std::string* header = nullptr);

struct StlDiff { int trisA = 0, trisB = 0; float maxAbs = 0.0f; int exactEqual = 0; bool ok = false; };
StlDiff compareStl(const std::string& a, const std::string& b);

struct StlBytes { bool ok = false; long long sizeA = 0, sizeB = 0, firstDiff = -1; };
StlBytes compareStlBytes(const std::string& a, const std::string& b);

}
