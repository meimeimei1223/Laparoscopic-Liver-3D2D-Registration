#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../../src/pyjson.h"

namespace fs = std::filesystem;

namespace pv {

using pj::V;
struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
[[noreturn]] void fail(const std::string& m) { throw Error(m); }

std::string readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary); if (!f) fail("cannot read " + p);
    std::ostringstream ss; ss << f.rdbuf(); return ss.str();
}
std::string f6s(const std::string& f) { if (f.size() >= 6) return f; return std::string(6 - f.size(), '0') + f; }

struct Cam { double fx = 0, fy = 0, cx = 0, cy = 0; int W = 0, H = 0; };
Cam readK(const std::string& path) {
    std::istringstream is(readFile(path)); Cam c; is >> c.fx >> c.fy >> c.cx >> c.cy; double w, h; is >> w >> h; c.W = (int)w; c.H = (int)h;
    if (!is || c.W <= 0) fail("bad K.txt " + path);
    return c;
}
struct Mesh { std::vector<cv::Vec3d> V; std::vector<cv::Vec3i> F; };
Mesh loadObj(const std::string& path) {
    std::ifstream f(path); if (!f) fail("cannot read " + path);
    Mesh m; std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("v ", 0) == 0) { std::istringstream is(line.substr(2)); double x, y, z; is >> x >> y >> z; m.V.emplace_back(x, y, z); }
        else if (line.rfind("f ", 0) == 0) {
            std::istringstream is(line.substr(2)); std::string tok; std::vector<int> id;
            while (is >> tok) { int k = std::atoi(tok.substr(0, tok.find('/')).c_str()); id.push_back(k > 0 ? k - 1 : (int)m.V.size() + k); }
            for (size_t k = 1; k + 1 < id.size(); ++k) m.F.emplace_back(id[0], id[k], id[k + 1]);
        }
    }
    return m;
}
cv::Vec3b hexBGR(const std::string& h) {
    unsigned v = 0; if (h.size() >= 7) v = (unsigned)std::strtoul(h.c_str() + 1, nullptr, 16);
    return cv::Vec3b((uchar)(v & 255), (uchar)((v >> 8) & 255), (uchar)((v >> 16) & 255));
}

struct Labels { std::vector<int> region; std::vector<std::vector<int>> rimR, rimL, falc; std::vector<cv::Vec3b> col; };
Labels loadLabels(const std::string& path) {
    const V J = pj::parse(readFile(path)); Labels L;
    for (const V& x : J.get("labels_region")->a) L.region.push_back((int)x.num());
    auto paths = [](const V* v, std::vector<std::vector<int>>& out) { if (!v) return; for (const V& p : v->a) { std::vector<int> q; for (const V& x : p.a) q.push_back((int)x.num()); out.push_back(q); } };
    if (const V* rp = J.get("rim_paths")) { paths(rp->get("R"), L.rimR); paths(rp->get("L"), L.rimL); }
    paths(J.get("falc_paths"), L.falc);
    if (const V* c = J.get("colors")) for (const V& x : c->a) L.col.push_back(hexBGR(x.s));
    while (L.col.size() < 8) L.col.push_back(cv::Vec3b(128, 128, 128));
    return L;
}
const cv::Scalar RIM_R(60, 60, 255), RIM_L(255, 120, 40), FALC(60, 220, 255), LIG(60, 220, 255), MASKC(255, 255, 255);
cv::Scalar layerColor(const std::string& k) {
    if (k == "sil_R") return cv::Scalar(80, 80, 255); if (k == "sil_L") return cv::Scalar(255, 140, 60);
    if (k == "lig") return LIG; if (k == "rim_R") return cv::Scalar(40, 40, 200); if (k == "rim_L") return cv::Scalar(200, 90, 20);
    return cv::Scalar(200, 200, 200);
}

void caption(cv::Mat& img, const std::vector<std::string>& lines0) {
    std::vector<std::string> lines;
    const int maxw = img.cols - 20;
    for (const std::string& l0 : lines0) {
        std::string rest = l0;
        while (!rest.empty()) {
            int base = 0; if (cv::getTextSize(rest, cv::FONT_HERSHEY_SIMPLEX, 0.62, 1, &base).width <= maxw) { lines.push_back(rest); break; }
            size_t cut = rest.size();
            while (cut > 1 && cv::getTextSize(rest.substr(0, cut), cv::FONT_HERSHEY_SIMPLEX, 0.62, 1, &base).width > maxw) { const size_t sp = rest.rfind(' ', cut - 1); cut = (sp == std::string::npos || sp == 0) ? cut - 1 : sp; }
            lines.push_back(rest.substr(0, cut)); rest = rest.substr(cut); while (!rest.empty() && rest[0] == ' ') rest.erase(0, 1);
        }
    }
    const int h = 26 * (int)lines.size() + 10;
    cv::Mat bar = img(cv::Rect(0, 0, img.cols, std::min(h, img.rows)));
    bar *= 0.35;
    for (size_t i = 0; i < lines.size(); ++i) {
        const cv::Point p(10, 24 + 26 * (int)i);
        cv::putText(img, lines[i], p, cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
        cv::putText(img, lines[i], p, cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}
cv::Mat fitWidth(const cv::Mat& img, int width) {
    if (width <= 0 || img.cols == width) return img.clone();
    cv::Mat o; cv::resize(img, o, cv::Size(width, (int)std::lround(img.rows * (double)width / img.cols)), 0, 0, cv::INTER_AREA); return o;
}
void writePng(const std::string& path, const cv::Mat& img) {
    if (fs::exists(path)) fail("STOP: " + path + " exists");
    const fs::path par = fs::path(path).parent_path(); if (!par.empty()) fs::create_directories(par);
    if (!cv::imwrite(path, img)) fail("imwrite failed " + path);
}

struct Raster {
    cv::Mat img, z; Cam c; double sc = 1;
    Raster(const cv::Mat& bg, const Cam& cam, double scale) : img(bg.clone()), z(bg.rows, bg.cols, CV_32F, cv::Scalar(std::numeric_limits<float>::infinity())), c(cam), sc(scale) {}
    bool proj(const cv::Vec3d& p, cv::Point2d& q) const { if (p[2] <= 1e-3) return false; q = cv::Point2d((c.fx * p[0] / p[2] + c.cx) * sc, (c.fy * p[1] / p[2] + c.cy) * sc); return true; }
};
cv::Vec3d xf(const cv::Matx33d& R, const cv::Vec3d& t, const cv::Vec3d& v) { return R * v + t; }
void drawMesh(Raster& r, const Mesh& m, const std::vector<cv::Vec3b>& fc, const cv::Matx33d& R, const cv::Vec3d& t, double alpha, cv::Mat* silhouette = nullptr) {
    std::vector<cv::Vec3d> P(m.V.size()); for (size_t i = 0; i < m.V.size(); ++i) P[i] = xf(R, t, m.V[i]);
    const int W = r.img.cols, H = r.img.rows;
    for (size_t f = 0; f < m.F.size(); ++f) {
        const cv::Vec3i& tri = m.F[f]; cv::Point2d q[3]; bool ok = true;
        for (int k = 0; k < 3; ++k) ok &= r.proj(P[tri[k]], q[k]);
        if (!ok) continue;
        const cv::Vec3d n = (P[tri[1]] - P[tri[0]]).cross(P[tri[2]] - P[tri[0]]); const double nn = cv::norm(n); if (nn <= 0) continue;
        const cv::Vec3d ctr = (P[tri[0]] + P[tri[1]] + P[tri[2]]) / 3.0;
        const double shade = 0.35 + 0.65 * std::fabs(n.dot(ctr) / (nn * cv::norm(ctr)));
        const cv::Vec3b col = fc[f];
        const int x0 = std::max(0, (int)std::floor(std::min({q[0].x, q[1].x, q[2].x}))), x1 = std::min(W - 1, (int)std::ceil(std::max({q[0].x, q[1].x, q[2].x})));
        const int y0 = std::max(0, (int)std::floor(std::min({q[0].y, q[1].y, q[2].y}))), y1 = std::min(H - 1, (int)std::ceil(std::max({q[0].y, q[1].y, q[2].y})));
        const double area = (q[1].x - q[0].x) * (q[2].y - q[0].y) - (q[2].x - q[0].x) * (q[1].y - q[0].y);
        if (std::fabs(area) < 1e-12) continue;
        for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
            const double px = x + 0.5, py = y + 0.5;
            const double w0 = ((q[1].x - px) * (q[2].y - py) - (q[2].x - px) * (q[1].y - py)) / area;
            const double w1 = ((q[2].x - px) * (q[0].y - py) - (q[0].x - px) * (q[2].y - py)) / area;
            const double w2 = 1 - w0 - w1;
            if (w0 < 0 || w1 < 0 || w2 < 0) continue;
            const float zz = (float)(w0 * P[tri[0]][2] + w1 * P[tri[1]][2] + w2 * P[tri[2]][2]);
            float& zb = r.z.at<float>(y, x); if (zz >= zb) continue; zb = zz;
            cv::Vec3b& o = r.img.at<cv::Vec3b>(y, x);
            for (int k = 0; k < 3; ++k) o[k] = (uchar)std::clamp((1 - alpha) * o[k] + alpha * col[k] * shade, 0.0, 255.0);
            if (silhouette) silhouette->at<uchar>(y, x) = 255;
        }
    }
}
void drawPath3D(Raster& r, const Mesh& m, const std::vector<int>& path, const cv::Matx33d& R, const cv::Vec3d& t, const cv::Scalar& col, int th) {

    auto visible = [&](const cv::Vec3d& p, const cv::Point2d& q) {
        const int x = (int)q.x, y = (int)q.y; if (x < 0 || y < 0 || x >= r.z.cols || y >= r.z.rows) return false;
        const float zb = r.z.at<float>(y, x); return !std::isfinite(zb) || p[2] <= zb + 3.0;
    };
    for (size_t k = 0; k + 1 < path.size(); ++k) {
        if (path[k] < 0 || path[k + 1] < 0 || path[k] >= (int)m.V.size() || path[k + 1] >= (int)m.V.size()) continue;
        const cv::Vec3d A = xf(R, t, m.V[path[k]]), B = xf(R, t, m.V[path[k + 1]]);
        cv::Point2d a, b; if (!r.proj(A, a) || !r.proj(B, b)) continue;
        const int ns = std::max(1, (int)std::ceil(cv::norm(b - a) / 2.0));
        cv::Point2d prev; bool prevVis = false;
        for (int i = 0; i <= ns; ++i) {
            const double u = (double)i / ns; const cv::Vec3d P = A + u * (B - A); cv::Point2d q; if (!r.proj(P, q)) { prevVis = false; continue; }
            const bool vis = visible(P, q);
            if (vis && prevVis) cv::line(r.img, prev, q, col, th, cv::LINE_AA);
            prev = q; prevVis = vis;
        }
    }
}
std::vector<cv::Vec3b> faceColors(const Mesh& m, const Labels& L) {
    std::vector<cv::Vec3b> fc(m.F.size(), cv::Vec3b(150, 150, 150));
    if (L.region.size() != m.V.size()) return fc;
    for (size_t f = 0; f < m.F.size(); ++f) {
        const int a = L.region[m.F[f][0]], b = L.region[m.F[f][1]], c = L.region[m.F[f][2]];
        const int k = (b == c) ? b : a;
        fc[f] = (k >= 0 && k < (int)L.col.size()) ? L.col[k] : cv::Vec3b(150, 150, 150);
    }
    return fc;
}
std::string g_variant = "both";
bool readPose(const std::string& path, const std::string& f6, int cand, cv::Matx33d& R, cv::Vec3d& t, std::string& src) {

    const V J = pj::parse(readFile(path));
    const V* e = nullptr;
    auto pick = [&](const V* c) { if (c && c->t == V::Arr && (int)c->a.size() > cand) e = &c->a[(size_t)cand]; };
    if (const V* fr = J.get("frames")) pick(fr->get(f6));
    else if (const V* rk = J.get("rank")) { if (const V* byv = rk->get(f6)) pick(byv->get(g_variant)); }
    else if (J.get("R") && J.get("t")) e = &J;
    else pick(J.get(f6));
    if (!e) return false;
    const V* Rv = e->get("R"); const V* tv = e->get("t");
    if (!Rv || !tv) return false;
    for (int i = 0; i < 3; ++i) { t[i] = tv->a[(size_t)i].num(); for (int j = 0; j < 3; ++j) R(i, j) = Rv->a[(size_t)i].a[(size_t)j].num(); }
    if (const V* s = e->get("source")) src = s->s;
    else if (e->get("view") && e->get("inp")) src = "stage A " + g_variant + " #" + std::to_string(cand + 1) + ": view " + std::to_string(e->get("view")->i) + " inp " +
                                                      std::to_string(e->get("inp")->i) + "  iou " + (e->get("iou") ? pj::repr(e->get("iou")->num()) : std::string("-"));
    return true;
}
std::map<std::string, std::string> kv(int argc, char** argv) { std::map<std::string, std::string> a; for (int i = 2; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1]; return a; }
int geti(std::map<std::string, std::string>& a, const char* k, int d) { return a.count(k) ? std::atoi(a[k].c_str()) : d; }
double getd(std::map<std::string, std::string>& a, const char* k, double d) { return a.count(k) ? std::atof(a[k].c_str()) : d; }
struct Depth { int W = 0, H = 0; std::vector<float> d; };
Depth readDepth(const std::string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) fail("cannot read " + path);
    uint32_t h[4]; f.read((char*)h, 16); if (f.gcount() != 16 || h[0] != 0x44455054u) fail("not a DEPT file " + path);
    Depth D; D.W = (int)h[1]; D.H = (int)h[2]; D.d.resize((size_t)D.W * D.H); f.read((char*)D.d.data(), (std::streamsize)(D.d.size() * 4));
    if (f.gcount() != (std::streamsize)(D.d.size() * 4)) fail("short depth file " + path);
    return D;
}

int cmdInputs(std::map<std::string, std::string>& a) {
    const std::string ds = a["--ds"], pt = a["--pt"], f6 = f6s(a["--frame"]), dir = ds + "/" + pt + "/" + f6;
    cv::Mat rgb = cv::imread(dir + "/rgb.png", cv::IMREAD_COLOR); if (rgb.empty()) fail("no rgb.png in " + dir);
    cv::Mat zone = cv::imread(dir + "/label_gt.png", cv::IMREAD_UNCHANGED), mask = cv::imread(dir + "/mask.png", cv::IMREAD_GRAYSCALE);
    const Labels L = loadLabels(ds + "/" + pt + "/model/labels.json");
    cv::Mat img = rgb * 0.75;
    std::map<int, long> zc;
    if (!zone.empty()) for (int y = 0; y < zone.rows; ++y) for (int x = 0; x < zone.cols; ++x) {
        const int k = zone.at<uchar>(y, x); if (k == 255) continue; ++zc[k];
        if (k < (int)L.col.size()) { cv::Vec3b& o = img.at<cv::Vec3b>(y, x); for (int c = 0; c < 3; ++c) o[c] = (uchar)(0.55 * o[c] + 0.45 * L.col[k][c]); }
    }
    long nm = 0;
    if (!mask.empty()) { nm = cv::countNonZero(mask > 127); std::vector<std::vector<cv::Point>> cs; cv::findContours(mask > 127, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE); cv::drawContours(img, cs, -1, MASKC, 2, cv::LINE_AA); }
    std::string lineInfo;
    if (a.count("--lines")) {
        const V J = pj::parse(readFile(a["--lines"])); const V* fr = J.get("frames"); const V* e = fr ? fr->get(pt + "/" + f6) : nullptr;
        if (e) for (const char* k : {"sil_R", "sil_L", "lig", "rim_R", "rim_L"}) {
            const V* x = e->get(k); int nl = 0;
            if (x && x->t == V::Obj && !(x->get("absent") && x->get("absent")->t == V::Bool && x->get("absent")->b) && x->get("lines"))
                for (const V& ln : x->get("lines")->a) {
                    std::vector<cv::Point> pts; for (const V& p : ln.a) if (p.t == V::Arr && p.a.size() >= 2) pts.emplace_back((int)std::lround(p.a[0].num()), (int)std::lround(p.a[1].num()));
                    if (pts.size() >= 2) { cv::polylines(img, pts, false, layerColor(k), 4, cv::LINE_AA); ++nl; }
                }
            lineInfo += std::string(" ") + k + ":" + std::to_string(nl);
        }
    }
    std::string zs; for (auto& kvp : zc) zs += " z" + std::to_string(kvp.first) + ":" + std::to_string(kvp.second);
    std::string dinfo;
    if (a.count("--depth")) { const Depth D = readDepth(a["--depth"]); long nv = 0; for (float v : D.d) nv += (std::isfinite(v) && v > 0); dinfo = "depth " + std::to_string(D.W) + "x" + std::to_string(D.H) + " valid " + std::to_string(nv); }
    cv::Mat o = fitWidth(img, geti(a, "--width", 960));
    caption(o, {a.count("--title") ? a["--title"] : "Step 1  inputs  " + pt + "/" + f6, "zones px" + zs + "   mask px " + std::to_string(nm), "lines" + lineInfo + (dinfo.empty() ? "" : "   " + dinfo)});
    writePng(a["--out"], o);
    return 0;
}
int cmdCloud(std::map<std::string, std::string>& a) {
    const std::string ds = a["--ds"], pt = a["--pt"], f6 = f6s(a["--frame"]), dir = ds + "/" + pt + "/" + f6;
    const Cam c = readK(dir + "/K.txt"); const Depth D = readDepth(a["--depth"]);
    cv::Mat zone = cv::imread(dir + "/label_gt.png", cv::IMREAD_UNCHANGED), mask = cv::imread(dir + "/mask.png", cv::IMREAD_GRAYSCALE);
    const Labels L = loadLabels(ds + "/" + pt + "/model/labels.json");
    std::vector<cv::Vec3d> P; std::vector<cv::Vec3b> C; cv::Vec3d ctr(0, 0, 0);
    for (int y = 0; y < D.H; y += 2) for (int x = 0; x < D.W; x += 2) {
        const float d = D.d[(size_t)y * D.W + x]; if (!(std::isfinite(d) && d > 0)) continue;
        if (!mask.empty() && mask.at<uchar>(y, x) <= 127) continue;
        const double z = d * 1000.0; const cv::Vec3d p((x - c.cx) / c.fx * z, (y - c.cy) / c.fy * z, z);
        P.push_back(p); ctr += p;
        const int k = zone.empty() ? 255 : zone.at<uchar>(y, x);
        C.push_back(k < (int)L.col.size() ? L.col[k] : cv::Vec3b(180, 180, 180));
    }
    if (P.empty()) fail("no depth points inside the mask");
    ctr /= (double)P.size();
    double rad = 0; for (auto& p : P) rad = std::max(rad, cv::norm(p - ctr));
    const double yaw = getd(a, "--yaw", 35) * CV_PI / 180, pitch = getd(a, "--pitch", -20) * CV_PI / 180;
    const cv::Matx33d Ry(std::cos(yaw), 0, std::sin(yaw), 0, 1, 0, -std::sin(yaw), 0, std::cos(yaw));
    const cv::Matx33d Rx(1, 0, 0, 0, std::cos(pitch), -std::sin(pitch), 0, std::sin(pitch), std::cos(pitch));
    const cv::Matx33d R = Rx * Ry; const cv::Vec3d t = -(R * ctr) + cv::Vec3d(0, 0, 1.7 * rad);
    Cam v = c; v.fx = v.fy = 1.1 * c.fx; v.cx = c.W / 2.0; v.cy = c.H / 2.0;
    cv::Mat bg(c.H, c.W, CV_8UC3, cv::Scalar(30, 30, 30)); Raster r(bg, v, 1.0);
    std::vector<size_t> ord(P.size()); for (size_t i = 0; i < P.size(); ++i) ord[i] = i;
    std::vector<double> zz(P.size()); for (size_t i = 0; i < P.size(); ++i) zz[i] = xf(R, t, P[i])[2];
    std::sort(ord.begin(), ord.end(), [&](size_t i, size_t j) { return zz[i] > zz[j]; });
    for (size_t i : ord) { cv::Point2d q; if (r.proj(xf(R, t, P[i]), q)) cv::circle(r.img, q, 2, cv::Scalar(C[i][0], C[i][1], C[i][2]), cv::FILLED); }
    cv::Mat o = fitWidth(r.img, geti(a, "--width", 960));
    caption(o, {a.count("--title") ? a["--title"] : "Step 2  depth point cloud  " + pt + "/" + f6, "points in mask (every 2nd px) " + std::to_string(P.size()) + "   view yaw " + a["--yaw"] + " pitch " + a["--pitch"]});
    writePng(a["--out"], o);
    return 0;
}
int cmdModelOrPose(std::map<std::string, std::string>& a, bool onImage) {
    const std::string ds = a["--ds"], pt = a["--pt"];
    const Mesh m = loadObj(ds + "/" + pt + "/model/liver.obj"); const Labels L = loadLabels(ds + "/" + pt + "/model/labels.json");
    cv::Matx33d R = cv::Matx33d::eye(); cv::Vec3d t(0, 0, 0); std::string src; Cam c; cv::Mat bg;
    const std::string f6 = a.count("--frame") ? f6s(a["--frame"]) : "";
    if (a.count("--variant")) g_variant = a["--variant"];
    if (a.count("--poses")) { if (!readPose(a["--poses"], f6, geti(a, "--cand", 0), R, t, src)) fail("no pose for frame " + f6 + " in " + a["--poses"]); }
    if (!f6.empty()) c = readK(ds + "/" + pt + "/" + f6 + "/K.txt");
    if (onImage) { bg = cv::imread(ds + "/" + pt + "/" + f6 + "/rgb.png", cv::IMREAD_COLOR); if (bg.empty()) fail("no rgb.png"); bg *= 0.8; }
    else {
        if (c.W == 0) { c.W = 1920; c.H = 1080; c.fx = c.fy = 1000; c.cx = 960; c.cy = 540; }
        bg = cv::Mat(c.H, c.W, CV_8UC3, cv::Scalar(30, 30, 30));
        if (!a.count("--poses")) {
            cv::Vec3d ctr(0, 0, 0); for (auto& v : m.V) ctr += v; ctr /= (double)m.V.size(); double rad = 0; for (auto& v : m.V) rad = std::max(rad, cv::norm(v - ctr));
            const double yaw = getd(a, "--yaw", 0) * CV_PI / 180; R = cv::Matx33d(std::cos(yaw), 0, std::sin(yaw), 0, 1, 0, -std::sin(yaw), 0, std::cos(yaw));
            t = -(R * ctr) + cv::Vec3d(0, 0, 2.4 * rad * c.fx / 1000.0);
        }
    }
    Raster r(bg, c, 1.0);
    cv::Mat sil(bg.rows, bg.cols, CV_8U, cv::Scalar(0));
    drawMesh(r, m, faceColors(m, L), R, t, onImage ? 0.45 : 1.0, &sil);
    if (onImage) { std::vector<std::vector<cv::Point>> cs; cv::findContours(sil, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE); cv::drawContours(r.img, cs, -1, cv::Scalar(255, 255, 255), 2, cv::LINE_AA); }
    for (auto& p : L.rimR) drawPath3D(r, m, p, R, t, RIM_R, 3);
    for (auto& p : L.rimL) drawPath3D(r, m, p, R, t, RIM_L, 3);
    for (auto& p : L.falc) drawPath3D(r, m, p, R, t, FALC, 3);
    cv::Mat o = fitWidth(r.img, geti(a, "--width", 960));
    std::vector<std::string> cap = {a.count("--title") ? a["--title"] : (onImage ? "Step 4-5  pose  " + pt + "/" + f6 : "Step 3  model  " + pt),
                                    "liver.obj " + std::to_string(m.V.size()) + " v / " + std::to_string(m.F.size()) + " f   rim R " + std::to_string(L.rimR.size()) + "  rim L " + std::to_string(L.rimL.size()) + "  falc " + std::to_string(L.falc.size()) + " paths"};
    if (!src.empty() && geti(a, "--source", 1) != 0) cap.push_back(src.substr(0, 110));   // --source 0: no source line (the GUI pictures)
    caption(o, cap);
    writePng(a["--out"], o);
    return 0;
}

Mesh loadOff(const std::string& path) {
    std::istringstream is(readFile(path)); std::string tok; Mesh m;
    is >> tok; if (tok != "OFF") fail("not an OFF file " + path);
    long nv = 0, nf = 0, ne = 0; is >> nv >> nf >> ne;
    for (long i = 0; i < nv; ++i) { double x, y, z; is >> x >> y >> z; m.V.emplace_back(x, y, z); }
    for (long i = 0; i < nf; ++i) { int k; is >> k; std::vector<int> id(k); for (int j = 0; j < k; ++j) is >> id[j]; for (int j = 1; j + 1 < k; ++j) m.F.emplace_back(id[0], id[j], id[j + 1]); }
    if (!is) fail("short OFF file " + path);
    return m;
}
Mesh loadStlCam(const std::string& path) {
    const std::string b = readFile(path); if (b.size() < 84) fail("short STL " + path);
    uint32_t nt = 0; std::memcpy(&nt, b.data() + 80, 4); if (b.size() < 84 + (size_t)nt * 50) fail("short STL " + path);
    Mesh m;
    for (uint32_t k = 0; k < nt; ++k) {
        for (int v = 0; v < 3; ++v) { float g[3]; std::memcpy(g, b.data() + 84 + (size_t)k * 50 + 12 + (size_t)v * 12, 12); m.V.emplace_back(g[0], -(double)g[1], -(double)g[2]); }
        m.F.emplace_back((int)k * 3, (int)k * 3 + 1, (int)k * 3 + 2);
    }
    return m;
}
Mesh followedTumour(const std::string& tumorObj, const std::string& follow) {
    Mesh m = loadObj(tumorObj); std::istringstream is(readFile(follow)); std::string l; size_t n = 0;
    while (std::getline(is, l)) { if (l.empty() || l[0] == '#') continue; std::istringstream q(l); double i, ti, mn, x, y, z; q >> i >> ti >> mn >> x >> y >> z; if (n < m.V.size()) m.V[n] = cv::Vec3d(x, y, z); ++n; }
    if (n != m.V.size()) fail("tumor_follow rows != tumor.obj vertices");
    return m;
}
int cmdMeshOrStl(std::map<std::string, std::string>& a, bool stl) {
    const std::string ds = a["--ds"], pt = a["--pt"], f6 = f6s(a["--frame"]);
    const Cam c = readK(ds + "/" + pt + "/" + f6 + "/K.txt");
    cv::Mat bg = cv::imread(ds + "/" + pt + "/" + f6 + "/rgb.png", cv::IMREAD_COLOR); if (bg.empty()) fail("no rgb.png"); bg *= 0.8;
    Raster r(bg, c, 1.0); std::vector<std::string> cap = {a.count("--title") ? a["--title"] : (stl ? "Step 10  tumour STL  " : "Step 9  BCF-FEM deformed liver  ") + pt + "/" + f6};
    if (stl) {
        const cv::Vec3b col1(60, 200, 60), col2(220, 120, 255);
        const Mesh m1 = loadStlCam(a["--stl"]); drawMesh(r, m1, std::vector<cv::Vec3b>(m1.F.size(), col1), cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), 0.85);
        cap.push_back("rigid STL (green): " + std::to_string(m1.F.size()) + " triangles  " + fs::path(a["--stl"]).filename().string());
        if (a.count("--stl2") && fs::exists(a["--stl2"])) {
            const Mesh m2 = loadStlCam(a["--stl2"]); Raster r2(r.img, c, 1.0); drawMesh(r2, m2, std::vector<cv::Vec3b>(m2.F.size(), col2), cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), 0.6); r.img = r2.img;
            cap.push_back("BCF STL (magenta): " + fs::path(a["--stl2"]).filename().string());
        }
    } else {
        cv::Matx33d R; cv::Vec3d t; std::string src;
        if (!readPose(a["--poses"], f6, 0, R, t, src)) fail("no pose for frame " + f6 + " in " + a["--poses"]);
        const Mesh m = loadOff(a["--off"]); cv::Mat sil(bg.rows, bg.cols, CV_8U, cv::Scalar(0));
        drawMesh(r, m, std::vector<cv::Vec3b>(m.F.size(), cv::Vec3b(70, 140, 220)), R, t, 0.45, &sil);
        std::vector<std::vector<cv::Point>> cs; cv::findContours(sil, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE); cv::drawContours(r.img, cs, -1, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
        cap.push_back("deformed liver surface " + std::to_string(m.V.size()) + " v / " + std::to_string(m.F.size()) + " f (rigid final pose)");
        if (a.count("--tumor") && a.count("--follow")) {
            const Mesh tm = followedTumour(a["--tumor"], a["--follow"]); Raster r2(r.img, c, 1.0);
            drawMesh(r2, tm, std::vector<cv::Vec3b>(tm.F.size(), cv::Vec3b(220, 120, 255)), R, t, 0.9); r.img = r2.img;
            cap.push_back("tumour after FEM (magenta), " + std::to_string(tm.V.size()) + " vertices");
        }
    }
    cv::Mat o = fitWidth(r.img, geti(a, "--width", 960)); caption(o, cap); writePng(a["--out"], o);
    return 0;
}

static size_t npyHeader(std::ifstream& f) { char m[10]; f.read(m, 10); if (std::string(m, 6) != std::string("\x93NUMPY", 6)) fail("not an npy file");
    const uint16_t hl = (uint16_t)((unsigned char)m[8] | ((unsigned char)m[9] << 8)); return 10 + (size_t)hl; }
int cmdTpl(std::map<std::string, std::string>& a) {
    const std::string dir = a["--dir"]; const Labels L = loadLabels(a["--labels"]);
    std::vector<long long> idx; { std::istringstream is(a["--index"]); std::string x; while (std::getline(is, x, ',')) if (!x.empty()) idx.push_back(std::stoll(x)); }
    std::ifstream fr(dir + "/reg.npy", std::ios::binary), fl(dir + "/lines.npy", std::ios::binary); if (!fr || !fl) fail("no reg.npy / lines.npy in " + dir);
    const size_t hr = npyHeader(fr), hlh = npyHeader(fl);
    const int cols = 4, cell = 192, rows = (int)((idx.size() + cols - 1) / cols);
    cv::Mat out(rows * cell + 0, cols * cell, CV_8UC3, cv::Scalar(30, 30, 30));
    const cv::Scalar lc[6] = {cv::Scalar(80, 80, 255), cv::Scalar(255, 140, 60), cv::Scalar(60, 220, 255), cv::Scalar(40, 40, 200), cv::Scalar(200, 90, 20), cv::Scalar(200, 200, 200)};
    for (size_t k = 0; k < idx.size(); ++k) {
        std::vector<signed char> rg(16384); std::vector<unsigned char> ln(16384);
        fr.seekg((std::streamoff)(hr + (size_t)idx[k] * 16384)); fr.read((char*)rg.data(), 16384);
        fl.seekg((std::streamoff)(hlh + (size_t)idx[k] * 16384)); fl.read((char*)ln.data(), 16384);
        cv::Mat t(128, 128, CV_8UC3, cv::Scalar(20, 20, 20));
        for (int i = 0; i < 16384; ++i) { const int z = rg[(size_t)i]; if (z >= 0 && z < (int)L.col.size()) t.at<cv::Vec3b>(i / 128, i % 128) = L.col[(size_t)z]; }
        for (int i = 0; i < 16384; ++i) for (int c = 0; c < 6; ++c) if ((ln[(size_t)i] >> c) & 1) { const cv::Scalar& s = lc[c]; t.at<cv::Vec3b>(i / 128, i % 128) = cv::Vec3b((uchar)s[0], (uchar)s[1], (uchar)s[2]); }
        cv::Mat big; cv::resize(t, big, cv::Size(cell - 8, cell - 8), 0, 0, cv::INTER_NEAREST);
        big.copyTo(out(cv::Rect((int)(k % cols) * cell + 4, (int)(k / cols) * cell + 4, cell - 8, cell - 8)));
        cv::putText(out, "#" + std::to_string(idx[k]), cv::Point((int)(k % cols) * cell + 8, (int)(k / cols) * cell + 22), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
    cv::Mat o(out.rows + 90, out.cols, CV_8UC3, cv::Scalar(30, 30, 30)); out.copyTo(o(cv::Rect(0, 90, out.cols, out.rows)));
    caption(o, {a.count("--title") ? a["--title"] : "Step 3  template dictionary", "128 x 128 templates: zones (colour) and line layers (sil R / L, lig, rim R / L)"});
    writePng(a["--out"], o);
    return 0;
}
int cmdGif(std::map<std::string, std::string>& a) {
    std::ifstream f(a["--list"]); if (!f) fail("cannot read " + a["--list"]);
    cv::Animation an(0); std::string line; const int width = geti(a, "--width", 960);
    while (std::getline(f, line)) {
        std::istringstream is(line); std::string p; int ms = 800; if (!(is >> p)) continue; is >> ms;
        cv::Mat im = cv::imread(p, cv::IMREAD_COLOR); if (im.empty()) fail("cannot read frame " + p);
        an.frames.push_back(fitWidth(im, width)); an.durations.push_back(ms);
    }
    if (an.frames.empty()) fail("no frames");
    const std::string out = a["--out"]; if (fs::exists(out)) fail("STOP: " + out + " exists");
    if (!cv::imwriteanimation(out, an)) fail("imwriteanimation failed " + out);
    std::printf("gif: %zu frames -> %s\n", an.frames.size(), out.c_str());
    return 0;
}

}

extern "C" __declspec(dllexport) int p2view_main(int argc, char** argv) {
    try {
        if (argc < 2) { std::fprintf(stderr, "p2view: inputs | cloud | model | pose | gif\n"); return 2; }
        const std::string cmd = argv[1]; auto a = pv::kv(argc, argv);
        if (!a.count("--out")) { std::fprintf(stderr, "p2view %s: --out is required\n", cmd.c_str()); return 2; }
        if (cmd == "inputs") return pv::cmdInputs(a);
        if (cmd == "cloud") return pv::cmdCloud(a);
        if (cmd == "model") return pv::cmdModelOrPose(a, false);
        if (cmd == "pose") return pv::cmdModelOrPose(a, true);
        if (cmd == "mesh") return pv::cmdMeshOrStl(a, false);
        if (cmd == "tpl") return pv::cmdTpl(a);
        if (cmd == "stl") return pv::cmdMeshOrStl(a, true);
        if (cmd == "gif") return pv::cmdGif(a);
        std::fprintf(stderr, "p2view: unknown command %s\n", cmd.c_str()); return 2;
    } catch (const std::exception& e) { std::fprintf(stderr, "p2view error: %s\n", e.what()); return 1; }
}
