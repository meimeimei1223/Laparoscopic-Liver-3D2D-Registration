#include "AppState.h"
#include "MiniJson.h"
#include "Stage3Mm.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <chrono>

namespace cm {

namespace {

void setErr3(std::string* err, const std::string& s) { if (err) *err = s; }

bool parseJsonFile(const std::string& path, JsonValue& out, std::string* err) {
    std::string text;
    if (!readTextFile(path, text)) { setErr3(err, "cannot read the JSON: " + path); return false; }
    try { out = JsonParser::parse(text); }
    catch (const std::exception& e) { setErr3(err, std::string(e.what()) + ": " + path); return false; }
    return true;
}

void readIndexPaths(const JsonValue& v, std::vector<std::vector<int>>& out) {
    out.clear();
    if (!v.isArr()) return;
    for (const auto& p : v.arr) {
        std::vector<int> path;
        if (p.isArr()) for (const auto& x : p.arr) path.push_back(x.asInt(-1));
        else if (p.isNum()) path.push_back(p.asInt(-1));
        if (!path.empty()) out.push_back(path);
    }

    if (!out.empty() && v.arr[0].isNum()) { std::vector<int> one; for (auto& p : out) one.insert(one.end(), p.begin(), p.end()); out.clear(); out.push_back(one); }
}
void readIndexSet(const JsonValue& v, std::vector<int>& out) {
    out.clear();
    if (!v.isArr()) return;
    for (const auto& x : v.arr) { if (x.isNum()) out.push_back(x.asInt(-1)); else if (x.isArr()) for (const auto& y : x.arr) out.push_back(y.asInt(-1)); }
}

struct Stats { double med = -1, p90 = -1, mean = -1, mx = -1; int n = 0; };
Stats stats(std::vector<double> v) {
    Stats s; s.n = (int)v.size(); if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    s.med = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    s.p90 = v[std::min(n - 1, (size_t)std::ceil(0.9 * n) - (n >= 10 ? 1 : 0))];
    double sum = 0; for (double x : v) sum += x; s.mean = sum / n; s.mx = v.back();
    return s;
}

}

double Band::length() const {
    double L = 0;
    for (auto& l : lines) for (size_t i = 1; i < l.size(); ++i) L += std::hypot(l[i][0] - l[i - 1][0], l[i][1] - l[i - 1][1]);
    return L;
}


bool loadLabelGt3(const std::string& curPath, const std::string& oldPath, const std::string& maskPath, LabelGtResult& out, std::string* err, bool rule8) {
    out = LabelGtResult();
    out.pathCur = curPath; out.pathOld = oldPath; out.pathMask = maskPath; out.rule8 = rule8;
    int W = 0, H = 0, ch = 0;
    if (!stbi_info(curPath.c_str(), &W, &H, &ch)) { setErr3(err, "no current label_gt: " + curPath); out.err = *err; return false; }
    if (ch != 1) { setErr3(err, fmt("current label_gt has %d channels (must be an 8-bit grey id image): %s", ch, curPath.c_str())); out.err = *err; return false; }
    std::vector<uint8_t> raw;
    if (!loadGray(curPath, raw, W, H)) { setErr3(err, "cannot read the current label_gt: " + curPath); out.err = *err; return false; }
    out.W = W; out.H = H;
    const size_t N = size_t(W) * H;
    std::vector<uint8_t> mask;
    if (!maskPath.empty()) {
        int mw = 0, mh = 0;
        if (loadGray(maskPath, mask, mw, mh) && mw == W && mh == H) out.haveMask = true;
        else { mask.clear(); log().add("[3-1] cannot read the mask, or size mismatch (outside-mask background step skipped): %s", maskPath.c_str()); }
    }
    out.cur.resize(N);
    for (size_t i = 0; i < N; ++i) {
        const uint8_t v = raw[i]; out.histCurRaw[v]++;
        uint8_t c = v;
        if (v == 255) c = 255;
        else if (v >= 8) { c = 255; out.coercedGe8++; }
        else if (rule8) { if (v == 6) c = kRimRClass; else if (v == 7) c = kRimLClass; }
        else if (v == 5) { c = 255; out.coerced5++; }
        if (out.haveMask && mask[i] == 0) { if (c != 255) out.coercedMaskOut++; c = 255; }
        if (out.haveMask && mask[i] > 0 && c == 255) out.inMaskUnlabeled++;
        out.cur[i] = c;
        out.histCur[c < kNumClass3 ? c : (c == kRimRClass ? kNumClass3 + 1 : (c == kRimLClass ? kNumClass3 + 2 : kNumClass3))]++;
    }
    if (!oldPath.empty()) {
        int ow = 0, oh = 0; std::vector<uint8_t> o;
        if (loadGray(oldPath, o, ow, oh) && ow == W && oh == H) {
            out.haveOld = true; out.old.resize(N);
            for (size_t i = 0; i < N; ++i) { uint8_t v = o[i]; if (v >= kNumClass) v = 255; out.old[i] = v; out.histOld[v < kNumClass ? v : kNumClass]++; if (v != out.cur[i]) out.diffPx++; }
        } else log().add("[3-1] cannot read the old label_gt, or size mismatch (no difference reported): %s", oldPath.c_str());
    }
    out.ok = true;
    return true;
}

void resamplePolyline1px(const std::vector<Pt2>& line, std::vector<std::array<float, 2>>& out) {
    if (line.empty()) return;
    if (line.size() == 1) { out.push_back({(float)line[0][0], (float)line[0][1]}); return; }
    for (size_t i = 1; i < line.size(); ++i) {
        const Pt2& a = line[i - 1]; const Pt2& b = line[i];
        const double len = std::hypot(b[0] - a[0], b[1] - a[1]);
        const int n = std::max(1, (int)std::ceil(len));
        for (int k = (i == 1 ? 0 : 1); k <= n; ++k) { const double t = (double)k / n; out.push_back({(float)(a[0] + (b[0] - a[0]) * t), (float)(a[1] + (b[1] - a[1]) * t)}); }
    }
}

bool loadBands3(const std::string& jsonPath, const std::string& frameKey, BandsResult& out, std::string* err) {
    out = BandsResult(); out.path = jsonPath; out.frameKey = frameKey;
    JsonValue J;
    if (!parseJsonFile(jsonPath, J, err)) { out.err = err ? *err : ""; return false; }
    out.format = J["format"].asStr(); out.version = J["version"].asInt();
    if (out.format != "echoliver-rgb-lines") log().add("[3-2] unexpected format: '%s' (echoliver-rgb-lines expected)", out.format.c_str());
    if (out.version != 3) log().add("[3-2] version %d (v3 expected)", out.version);
    const JsonValue& frames = J["frames"];
    if (!frames.isObj()) { setErr3(err, "no frames: " + jsonPath); out.err = *err; return false; }
    out.nFramesTotal = (int)frames.size();
    if (!frames.has(frameKey)) { setErr3(err, fmt("frames[\"%s\"] missing (of %d frames): %s", frameKey.c_str(), out.nFramesTotal, jsonPath.c_str())); out.err = *err; return false; }
    const JsonValue& fr = frames[frameKey];
    for (int k = 0; k < kNumBands; ++k) {
        Band& b = out.band[k];
        if (!fr.has(kBandKeys[k])) { b.present = false; continue; }
        const JsonValue& e = fr[kBandKeys[k]];
        b.present = true; b.absent = e["absent"].asBool(false);
        const JsonValue& ls = e["lines"];
        if (ls.isArr()) for (const auto& l : ls.arr) {
            std::vector<Pt2> line;
            if (l.isArr()) for (const auto& p : l.arr) if (p.isArr() && p.size() >= 2) line.push_back({p[0].asNum(), p[1].asNum()});
            if (!line.empty()) b.lines.push_back(line);
        }
        if (b.absent) b.lines.clear();
        for (auto& l : b.lines) resamplePolyline1px(l, out.dots[k]);
    }
    out.ok = true;
    return true;
}

bool loadLabels3D(const std::string& jsonPath, int objNV, Labels3DResult& out, std::string* err, bool r4) {
    out = Labels3DResult(); out.path = jsonPath; out.objNV = objNV;
    JsonValue J;
    if (!parseJsonFile(jsonPath, J, err)) { out.err = err ? *err : ""; return false; }
    out.nV = J["n_vertices"].asInt(); out.nF = J["n_faces"].asInt();
    out.savedAt = J["saved_at"].asStr(); out.regionRimVersion = J["region_rim_version"].asInt();
    const JsonValue& reg = J["labels_region"];
    if (!reg.isArr()) { setErr3(err, "no labels_region: " + jsonPath); out.err = *err; return false; }
    out.region.resize(reg.size());
    for (size_t i = 0; i < reg.size(); ++i) { const int v = reg[i].asInt(255); out.region[i] = (v >= 0 && v < kNumClass3) ? (uint8_t)v : 255; out.regionHist[out.region[i] < kNumClass3 ? out.region[i] : kNumClass3]++; }
    static const JsonValue kNoLabels; const JsonValue& lab = r4 ? kNoLabels : J["labels"];
    if (lab.isArr()) { out.labels8.resize(lab.size()); for (size_t i = 0; i < lab.size(); ++i) { const int v = lab[i].asInt(255); out.labels8[i] = (v >= 0 && v < kNumClass) ? (uint8_t)v : 255; out.labels8Hist[out.labels8[i] < kNumClass ? out.labels8[i] : kNumClass]++; } }
    readIndexPaths(J["rim_paths"]["R"], out.rimR);
    readIndexPaths(J["rim_paths"]["L"], out.rimL);
    readIndexPaths(J["falc_paths"], out.falc);
    if (!r4) readIndexSet(J["gb_bed"], out.gbBed);
    if (!r4) readIndexSet(J["falciform"], out.falciform);
    if (r4) for (uint8_t v : out.region) if (v > 5) { setErr3(err, "labels_region has values other than 0..5: " + jsonPath); out.err = err ? *err : ""; return false; }
    const JsonValue& c = J["centroid"]; if (c.isArr() && c.size() >= 3) for (int k = 0; k < 3; ++k) out.centroid[k] = c[k].asNum();
    if (out.nV <= 0) out.nV = (int)out.region.size();
    std::string problems;
    if ((int)out.region.size() != out.nV) problems += fmt("labels_region length %zu != n_vertices %d; ", out.region.size(), out.nV);
    if (objNV > 0 && out.nV != objNV) problems += fmt("n_vertices %d != liver.obj vertex count %d; ", out.nV, objNV);
    const int nMax = objNV > 0 ? objNV : out.nV;
    int bad = 0;
    auto chk = [&](const std::vector<int>& p) { for (int i : p) if (i < 0 || i >= nMax) ++bad; };
    for (auto& p : out.rimR) chk(p); for (auto& p : out.rimL) chk(p); for (auto& p : out.falc) chk(p); chk(out.gbBed); chk(out.falciform);
    if (bad) problems += fmt("vertex indices out of range: %d; ", bad);
    if (!problems.empty()) { setErr3(err, problems + jsonPath); out.err = *err; return false; }
    out.ok = true;
    return true;
}


}
