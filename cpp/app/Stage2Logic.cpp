#include "AppState.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <algorithm>

namespace cm {

bool resolveStage2Inputs(const Stage2PathArgs& a, eb::Inputs& out, std::string& workDir, std::string* note, std::string* err) {
    eb::Inputs in;
    in.patient = a.patient; in.frame = a.frame; in.seed = (uint32_t)a.seed;
    in.mode = a.mode == S2M_MM_FIXED ? eb::Mode::MM_FIXED : eb::Mode::AAA;
    in.ctrlG = a.ctrlG; in.threads = a.threads; in.e6Poses = a.e6Poses; in.verbatimDriver = a.verbatimDriver;
    const std::string frame6 = fmt("%06d", a.frame);
    const std::string ptDir = joinPath(a.datasetRoot, a.patient);
    in.datasetKTxt = joinPath(joinPath(ptDir, frame6), "K.txt");
    in.modelDir = joinPath(ptDir, "model");
    std::string n;
    const std::string cache = joinPath(joinPath(a.cacheRoot, a.patient), frame6);
    in.archivedObj.clear();
    in.depthBin = joinPath(cache, "depth_metric.bin");
    in.maskPng = joinPath(joinPath(ptDir, frame6), "mask.png");
    in.labelPng = joinPath(joinPath(ptDir, frame6), "label_gt.png");
    in.intrinsicsTxt.clear();
    if (!fileExists(in.depthBin)) { if (err) *err = "no depth file: " + in.depthBin; return false; }
    n = "OBJ round trip from the depth file: " + cache;
    if (!fileExists(in.datasetKTxt)) { if (err) *err = "no K.txt: " + in.datasetKTxt; return false; }
    if (!dirExists(in.modelDir)) { if (err) *err = "no model folder: " + in.modelDir; return false; }

    const std::string refLog = joinPath(a.refLogDir, logFileName(a.seed, a.patient, a.frame));
    if (fileExists(refLog)) in.refLog = refLog; else n += "  no reference log: " + baseName(refLog);
    const std::string refStl = joinPath(joinPath(a.refStlRoot, a.patient), fmt("tumor_single_onnx_%s_%s_s%d/%s.stl", "A_ep1", "G100auto", a.seed, a.stem.c_str()));
    if (!a.stem.empty() && fileExists(refStl)) in.refStl = refStl; else n += "  no reference STL: " + baseName(refStl);
    workDir = joinPath(a.workRoot, fmt("s%d_%s_f%d_%s", a.seed, a.patient.c_str(), a.frame, a.mode == S2M_MM_FIXED ? "mm" : "aaa"));
    if (!makeDirs(workDir)) { if (err) *err = "cannot create workDir: " + workDir; return false; }
    in.workDir = workDir;
    out = in;
    if (note) *note = n;
    return true;
}


}
