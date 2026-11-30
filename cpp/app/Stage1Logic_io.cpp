#include "Stage1Logic.h"
#include <Eigen/Dense>
#include <chrono>
#include <map>
#include <array>
#include <limits>

namespace cm {

namespace {

void setErr(std::string* err, const std::string& s) { if (err) *err = s; }

void emit(const LogFn& fn, const std::string& s) { if (fn) fn(s); else log().addRaw(s); }

void mean3(const std::vector<double>& p, double c[3]) {
    c[0] = c[1] = c[2] = 0;
    const size_t n = p.size() / 3;
    if (!n) return;
    for (size_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) c[k] += p[i * 3 + k];
    for (int k = 0; k < 3; ++k) c[k] /= double(n);
}

void absor(const std::vector<double>& A, const std::vector<double>& B, double R[9], double t[3]) {
    const size_t n = A.size() / 3;
    double cA[3], cB[3]; mean3(A, cA); mean3(B, cB);
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < n; ++i) {
        Eigen::Vector3d a(A[i*3] - cA[0], A[i*3+1] - cA[1], A[i*3+2] - cA[2]);
        Eigen::Vector3d b(B[i*3] - cB[0], B[i*3+1] - cB[1], B[i*3+2] - cB[2]);
        H += a * b.transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3d U = svd.matrixU(), V = svd.matrixV();
    const double d = (V * U.transpose()).determinant() < 0 ? -1.0 : 1.0;
    Eigen::Matrix3d D = Eigen::Matrix3d::Identity(); D(2, 2) = d;
    const Eigen::Matrix3d Rm = V * D * U.transpose();
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) R[r*3+c] = Rm(r, c);
    Eigen::Vector3d ca(cA[0], cA[1], cA[2]), cb(cB[0], cB[1], cB[2]);
    const Eigen::Vector3d tv = cb - Rm * ca;
    for (int k = 0; k < 3; ++k) t[k] = tv[k];
}

}

bool loadRgbAndK(FrameInputs& fi, std::string* err) {
    fi.hasRgb = fi.hasK = false;
    const std::string rgbPath = joinPath(fi.dir, "rgb.png"), kPath = joinPath(fi.dir, "K.txt");
    int W = 0, H = 0;
    if (!loadRgba(rgbPath, fi.rgb, W, H)) { setErr(err, "cannot read rgb.png: " + rgbPath); return false; }
    fi.W = W; fi.H = H; fi.hasRgb = true;
    if (!loadK(kPath, fi.K)) { setErr(err, "cannot read K.txt: " + kPath); return false; }
    fi.hasK = true;
    if (fi.K.W != W || fi.K.H != H)
        log().add("[RGB+K] warning: K.txt W,H=%d,%d differs from rgb.png %dx%d", fi.K.W, fi.K.H, W, H);
    return true;
}

bool loadMask(FrameInputs& fi, std::string* err) {
    fi.hasMask = false; fi.fgPixels = 0;
    const std::string path = joinPath(fi.dir, "mask.png");
    int W = 0, H = 0;
    std::vector<uint8_t> m;
    if (!loadGray(path, m, W, H)) { setErr(err, "cannot read mask.png: " + path); return false; }
    if (fi.hasRgb && (W != fi.W || H != fi.H)) {
        setErr(err, fmt("mask.png size %dx%d differs from rgb.png %dx%d", W, H, fi.W, fi.H)); return false;
    }
    if (!fi.hasRgb) { fi.W = W; fi.H = H; }
    fi.mask.swap(m);
    long n = 0; for (uint8_t v : fi.mask) if (v > 0) ++n;
    fi.fgPixels = n; fi.hasMask = true;
    return true;
}

bool loadLabel8(FrameInputs& fi, std::string* err, const std::string& labelFile) {
    fi.hasLabel = false;
    for (auto& h : fi.labelHist) h = 0;
    const std::string path = joinPath(fi.dir, labelFile);
    int W = 0, H = 0, ch = 0;

    if (!stbi_info(path.c_str(), &W, &H, &ch)) { setErr(err, "no label image: " + path); return false; }
    if (ch != 1) { setErr(err, fmt("label image has %d channels (must be an 8-bit grey id image): %s", ch, path.c_str())); return false; }
    std::vector<uint8_t> l;
    if (!loadGray(path, l, W, H)) { setErr(err, "cannot read the label image: " + path); return false; }
    if (fi.W > 0 && (W != fi.W || H != fi.H)) {
        setErr(err, fmt("label image size %dx%d differs from rgb %dx%d", W, H, fi.W, fi.H)); return false;
    }
    if (fi.W == 0) { fi.W = W; fi.H = H; }
    for (auto& v : l) {
        if (v < kNumClass) fi.labelHist[v]++;
        else { v = kUnlabeled; fi.labelHist[kNumClass]++; }
    }
    fi.label8.swap(l); fi.hasLabel = true;
    return true;
}

bool loadDepthMetricBin(const std::string& path, DepthMap& out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { setErr(err, "no depth_metric.bin: " + path); return false; }
    uint32_t hdr[4] = {0, 0, 0, 0};
    f.read(reinterpret_cast<char*>(hdr), 16);
    if (f.gcount() != 16 || hdr[0] != 0x44455054u) { setErr(err, "depth_metric.bin header is not DEPT: " + path); return false; }
    const uint32_t W = hdr[1], H = hdr[2];
    if (W == 0 || H == 0 || W > 16384 || H > 16384) { setErr(err, fmt("depth_metric.bin has an invalid W,H (%u,%u): %s", W, H, path.c_str())); return false; }
    DepthMap dm;
    dm.W = int(W); dm.H = int(H);
    dm.d.resize(size_t(W) * H);
    const std::streamsize bytes = std::streamsize(dm.d.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(dm.d.data()), bytes);
    if (f.gcount() != bytes) { setErr(err, fmt("depth_metric.bin is too short (expected %lld B): %s", (long long)(16 + bytes), path.c_str())); return false; }
    dm.path = path;
    depthRange(dm, nullptr, false, dm.dmin, dm.dmax);
    dm.fromCache = out.fromCache; dm.seconds = out.seconds; dm.cmdLine = out.cmdLine;
    out = std::move(dm);
    return true;
}

void depthRange(const DepthMap& dm, const FrameInputs* fi, bool maskOnly, float& dmin, float& dmax) {
    dmin = std::numeric_limits<float>::max(); dmax = -std::numeric_limits<float>::max();
    const bool useMask = maskOnly && fi && fi->mask.size() == dm.d.size();
    bool any = false;
    for (size_t i = 0; i < dm.d.size(); ++i) {
        if (useMask && fi->mask[i] == 0) continue;
        const float v = dm.d[i];
        if (!(v > 0.f) || !std::isfinite(v)) continue;
        if (v < dmin) dmin = v;
        if (v > dmax) dmax = v;
        any = true;
    }
    if (!any) dmin = dmax = 0.f;
}

#ifdef _WIN32

static int runChild(const std::string& cmdLine, const std::string& cwd, const std::string& logPath, double& seconds, std::string* err) {
    SECURITY_ATTRIBUTES sa{}; sa.nLength = sizeof sa; sa.bInheritHandle = TRUE;
    HANDLE hLog = CreateFileA(toBackslash(logPath).c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hLog == INVALID_HANDLE_VALUE) { setErr(err, "cannot open the log: " + logPath); return -1; }
    STARTUPINFOA si{}; si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = hLog; si.hStdError = hLog; si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    std::vector<char> cmd(cmdLine.begin(), cmdLine.end()); cmd.push_back('\0');
    const auto t0 = std::chrono::steady_clock::now();
    const BOOL ok = CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr,
                                   toBackslash(cwd).c_str(), &si, &pi);
    if (!ok) { CloseHandle(hLog); setErr(err, fmt("CreateProcess failed (err=%lu): %s", (unsigned long)GetLastError(), cmdLine.c_str())); return -1; }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0; GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(hLog);
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return int(code);
}
#endif

static bool loadLiverLabels(const std::string& path, size_t nV, std::vector<uint8_t>& out, std::string& header, std::string* err) {
    out.clear(); header.clear();
    std::ifstream f(path);
    if (!f) { setErr(err, "no liver_labels.txt: " + path); return false; }
    std::string line; long bad = 0;
    while (std::getline(f, line)) {
        const size_t a = line.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) continue;
        if (line[a] == '#') { if (header.empty()) { header = line.substr(a); while (!header.empty() && (header.back() == '\r' || header.back() == '\n')) header.pop_back(); } continue; }
        char* end = nullptr;
        const long v = std::strtol(line.c_str() + a, &end, 10);
        if (end == line.c_str() + a || v < 0 || v >= kNumClass) { bad++; continue; }
        out.push_back(uint8_t(v));
    }
    if (bad) { setErr(err, fmt("liver_labels.txt has %ld invalid lines (one integer 0..%d per line): %s", bad, kNumClass - 1, path.c_str())); out.clear(); return false; }
    if (nV > 0 && out.size() != nV) { setErr(err, fmt("liver_labels.txt has %zu lines but the model has %zu vertices: %s", out.size(), nV, path.c_str())); out.clear(); return false; }
    return true;
}

bool loadLiverModel(const std::string& modelDir, LiverModel& out, std::string* err, const std::string& tumorOverride, bool readLiverLabels, bool readTumor) {
    out = LiverModel();
    out.dir = modelDir;
    std::string all;
    const std::string liverPath = joinPath(modelDir, "liver.obj"), labelPath = joinPath(modelDir, "liver_labels.txt"), tumorPath = tumorOverride.empty() ? joinPath(modelDir, "tumor.obj") : tumorOverride;
    if (loadObj(liverPath, out.liver)) {
        out.hasLiver = true;
        const size_t nV = out.liver.nV();
        double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
        for (size_t i = 0; i < nV; ++i) for (int k = 0; k < 3; ++k) {
            const double v = out.liver.Vd[i*3+k];
            out.centroid[k] += v; mn[k] = std::min(mn[k], v); mx[k] = std::max(mx[k], v);
        }
        for (int k = 0; k < 3; ++k) out.centroid[k] /= double(nV);
        out.aabbDiag = std::sqrt((mx[0]-mn[0])*(mx[0]-mn[0]) + (mx[1]-mn[1])*(mx[1]-mn[1]) + (mx[2]-mn[2])*(mx[2]-mn[2]));
        std::string e;
        if (!readLiverLabels) {}
        else if (loadLiverLabels(labelPath, nV, out.vlabel, out.labelHeader, &e)) {
            out.hasLabels = true;
            for (uint8_t v : out.vlabel) out.countPerClass[v]++;
        } else all += e + " / ";
    } else all += "cannot read liver.obj: " + liverPath + " / ";
    if (!readTumor) {}
    else if (loadObj(tumorPath, out.tumor)) out.hasTumor = true;
    else all += "cannot read tumor.obj: " + tumorPath + " / ";
    if (!all.empty()) { setErr(err, all); return false; }
    return true;
}

double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return -1;
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

bool umeyama(const std::vector<double>& A, const std::vector<double>& B, double& s, double R[9], double t[3], double* rms, std::string* err) {
    const size_t N = A.size() / 3;
    if (N < 3 || A.size() != B.size()) { setErr(err, fmt("Umeyama: invalid point counts (A=%zu, B=%zu)", A.size() / 3, B.size() / 3)); return false; }
    using Mat = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
    Eigen::Map<const Mat> MA(A.data(), N, 3), MB(B.data(), N, 3);
    const Eigen::RowVector3d ca = MA.colwise().mean(), cb = MB.colwise().mean();
    const Mat A0 = MA.rowwise() - ca, B0 = MB.rowwise() - cb;
    const Eigen::Matrix3d C = B0.transpose() * A0 / double(N);
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(C, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3d U = svd.matrixU(), Vt = svd.matrixV().transpose();
    const Eigen::Vector3d S = svd.singularValues();
    const double d = (U * Vt).determinant() < 0 ? -1.0 : 1.0;
    Eigen::Matrix3d D = Eigen::Matrix3d::Identity(); D(2, 2) = d;
    const Eigen::Matrix3d Rm = U * D * Vt;
    const double varA = A0.rowwise().squaredNorm().mean();
    if (!(varA > 0)) { setErr(err, "Umeyama: A is degenerate"); return false; }
    s = (S[0] + S[1] + d * S[2]) / varA;
    const Eigen::Vector3d tv = cb.transpose() - s * Rm * ca.transpose();
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) R[r*3+c] = Rm(r, c);
    for (int k = 0; k < 3; ++k) t[k] = tv[k];
    if (rms) {
        const Mat P = (s * MA * Rm.transpose()).rowwise() + tv.transpose();
        *rms = std::sqrt((P - MB).rowwise().squaredNorm().mean());
    }
    return true;
}

bool loadGtProfile(const std::string& path, std::vector<double>& pts, std::string* err) {
    pts.clear();
    std::ifstream f(path);
    if (!f) { setErr(err, "no GT contour: " + path); return false; }
    std::string line;
    while (std::getline(f, line)) {
        const size_t a = line.find_first_not_of(" \t\r\n");
        if (a == std::string::npos || line[a] == '#') continue;
        std::istringstream is(line.substr(a)); double x, y, z;
        if (is >> x >> y >> z) { pts.push_back(x); pts.push_back(y); pts.push_back(z); }
    }
    if (pts.empty()) { setErr(err, "GT contour has no points: " + path); return false; }
    return true;
}

double treFrame(const std::vector<double>& gt, const std::vector<double>& tumorUnique, int kIcp, std::vector<double>* corr) {
    const size_t M = gt.size() / 3, N = tumorUnique.size() / 3;
    if (M == 0 || N == 0) return -1;

    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double cT[3], cP[3]; mean3(tumorUnique, cT); mean3(gt, cP);
    double t[3] = {cT[0] - cP[0], cT[1] - cP[1], cT[2] - cP[2]};
    std::vector<double> T(M * 3);
    for (int it = 0; it < std::max(1, kIcp); ++it) {

        for (size_t i = 0; i < M; ++i) {
            double q[3]; matVec3(R, &gt[i*3], q);
            for (int k = 0; k < 3; ++k) q[k] += t[k];
            double best = std::numeric_limits<double>::max(); size_t bj = 0;
            for (size_t j = 0; j < N; ++j) {
                const double dx = q[0] - tumorUnique[j*3], dy = q[1] - tumorUnique[j*3+1], dz = q[2] - tumorUnique[j*3+2];
                const double d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < best) { best = d2; bj = j; }
            }
            for (int k = 0; k < 3; ++k) T[i*3+k] = tumorUnique[bj*3+k];
        }
        absor(gt, T, R, t);
    }

    double sum = 0;
    for (size_t i = 0; i < M; ++i) {
        const double dx = gt[i*3] - T[i*3], dy = gt[i*3+1] - T[i*3+1], dz = gt[i*3+2] - T[i*3+2];
        sum += std::sqrt(dx*dx + dy*dy + dz*dz);
    }
    if (corr) *corr = T;
    return sum / double(M);
}

}
