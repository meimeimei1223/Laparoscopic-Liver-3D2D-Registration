// zlreg source: an input set from single files (a frame image, the camera, the liver model with its 3D annotation, the 2D annotation of
// the frame, the depth), in the layout of the input sets of the paper, so that zlreg init / row ag / row reg can use it.
//
//   zlreg source --root <folder> --set <name> --pt <patient> --camera <K.txt | camera file> --model <liver.obj> --labels <labels.json>
//                --image <png/jpg> [--annotation <json>] [--depth <depth_metric.bin>]   (--image starts a frame; repeat for every frame)
//
// Camera: K.txt ("fx fy cx cy W H": the image is already undistorted) or a camera file of the dataset (<fx>, <fy>, <cx>, <cy>, <k1>,
// <k2>, <p1>, <p2>, <k3>, <width>; the image is distorted). As in python/prepare_dataset.py and python/undistort_zones_lines.py:
// a 3840 x 2160 image is halved with cv::INTER_AREA; K = the K of the file x (image width / <width>); the maps of
// cv::initUndistortRectifyMap(K, dist, none, K, size, CV_32FC1); rgb.png = bilinear remap; the zones = nearest remap with 255 outside;
// the line points = cv::undistortPoints(P = K), rounded to 3 decimals (as numpy: rint(x * 1000) / 1000); polylines with fewer than
// 2 points are dropped, "absent" is kept, the gallbladder layer is empty. With K.txt nothing is undistorted.
// The 2D annotation is the file of the annotation tool (as data_package/hand): zone_rle = [value, count, ...] of the zone map in row
// order (zones 0-5, 255 = not liver) and lines = {layer: {"absent", "lines"}} in the pixels of the image given.
// Output under <root>: inputs/<set>/DatasetEchoLiver/<pt>/{<frame>/rgb.png, K.txt, label_gt.png, mask.png; model/liver.obj,
// model/labels.json; frame_stems.txt}, inputs/<set>/lines.json, depth/<set>/<pt>/<frame>/depth_metric.bin, rules/dom_<set>.json
// (the dominant-zone rule of python/dom_rule.py) and source_<set>_<pt>.json (what came from where).
#include "pyjson.h"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using pj::V;

namespace {
std::string readAll(const std::string& p) { std::ifstream f(p, std::ios::binary); std::ostringstream s; s << f.rdbuf(); return s.str(); }
void writeAll(const std::string& p, const std::string& s) { fs::create_directories(fs::path(p).parent_path()); std::ofstream f(p, std::ios::binary); f << s; }
int fail(const std::string& m) { std::fprintf(stderr, "zlreg source: %s\n", m.c_str()); return 1; }
std::string fmt6(double x) { char b[64]; std::snprintf(b, sizeof b, "%.6f", x); return b; }

struct Cam { double fx = 0, fy = 0, cx = 0, cy = 0, width = 0; double dist[5] = {0, 0, 0, 0, 0}; bool distorted = false; int kW = 0, kH = 0; };
bool readCamera(const std::string& p, Cam& c, std::string& err) {
    const std::string t = readAll(p);
    if (t.empty()) { err = "cannot read the camera file " + p; return false; }
    if (t.find('<') == std::string::npos) {   // K.txt: fx fy cx cy W H
        std::istringstream is(t); double w = 0, h = 0; is >> c.fx >> c.fy >> c.cx >> c.cy >> w >> h;
        if (!is || c.fx <= 0) { err = "K.txt must hold fx fy cx cy W H: " + p; return false; }
        c.kW = (int)w; c.kH = (int)h; c.width = w; return true;
    }
    auto tag = [&](const char* k, double& v, bool need) {
        const std::regex re(std::string("<") + k + ">([^<]+)</" + k + ">"); std::smatch m;
        if (std::regex_search(t, m, re)) { v = std::stod(m[1].str()); return true; }
        if (need) err = std::string("no <") + k + "> in " + p; return !need; };
    double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;
    if (!tag("fx", c.fx, true) || !tag("fy", c.fy, true) || !tag("cx", c.cx, true) || !tag("cy", c.cy, true) || !tag("k1", k1, true) || !tag("k2", k2, true) ||
        !tag("p1", p1, true) || !tag("p2", p2, true) || !tag("k3", k3, true)) return false;
    tag("width", c.width, false);
    c.dist[0] = k1; c.dist[1] = k2; c.dist[2] = p1; c.dist[3] = p2; c.dist[4] = k3; c.distorted = true; return true;
}
std::vector<uint8_t> unrle(const V& r, int W, int H, std::string& err) {
    std::vector<uint8_t> z; z.reserve((size_t)W * H);
    for (size_t i = 0; i + 1 < r.a.size(); i += 2) { const int v = (int)r.a[i].num(); const long long n = (long long)r.a[i + 1].num(); z.insert(z.end(), (size_t)n, (uint8_t)v); }
    if (z.size() != (size_t)W * H) { err = "the run-length code covers " + std::to_string(z.size()) + " pixels, not " + std::to_string(W) + " x " + std::to_string(H); z.clear(); }
    return z;
}
double rint3(double x) { return std::nearbyint(x * 1000.0) / 1000.0; }   // numpy round(x, 3)
const char* LAYERS[6] = {"sil_R", "sil_L", "lig", "gb", "rim_R", "rim_L"};
const char* BANDS[5] = {"sil_R", "sil_L", "lig", "rim_R", "rim_L"};
const char* DESC[6] = {"silhouette, right", "silhouette, left", "falciform ligament", "gallbladder (absent)", "rim, right", "rim, left"};
}  // namespace

int zl_source_main(int argc, char** argv) {
    std::string root, set, pt, camF, model, labels; struct Fr { std::string image, ann, depth; }; std::vector<Fr> fr;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--root") root = v; else if (k == "--set") set = v; else if (k == "--pt") pt = v; else if (k == "--camera") camF = v;
        else if (k == "--model") model = v; else if (k == "--labels") labels = v; else if (k == "--image") fr.push_back({v, "", ""});
        else if (k == "--annotation") { if (fr.empty()) return fail("--annotation before --image"); fr.back().ann = v; }
        else if (k == "--depth") { if (fr.empty()) return fail("--depth before --image"); fr.back().depth = v; }
        else return fail("unknown argument " + k);
    }
    if (root.empty() || set.empty() || pt.empty() || camF.empty() || model.empty() || labels.empty() || fr.empty())
        return fail("usage: zlreg source --root <folder> --set <name> --pt <patient> --camera <K.txt | camera file> --model <liver.obj> --labels <labels.json> "
                    "--image <png/jpg> [--annotation <json>] [--depth <depth_metric.bin>] [--image ...]");
    const std::string ds = root + "/inputs/" + set + "/DatasetEchoLiver", pd = ds + "/" + pt;
    if (fs::exists(pd)) return fail("exists: " + pd);
    Cam cam; std::string err; if (!readCamera(camF, cam, err)) return fail(err);
    // the model and its 3D annotation, as given
    for (const auto& [src, dst] : std::vector<std::pair<std::string, std::string>>{{model, pd + "/model/liver.obj"}, {labels, pd + "/model/labels.json"}}) {
        const std::string b = readAll(src); if (b.empty()) return fail("cannot read " + src); writeAll(dst, b); }
    V linesDoc; try { linesDoc = pj::parse(readAll(root + "/inputs/" + set + "/lines.json")); } catch (...) {
        linesDoc = V::obj(); linesDoc.set("format", V::str("echoliver-rgb-lines")); linesDoc.set("version", V::integer(4));
        linesDoc.set("coords", V::str("image pixels of rgb.png (x right, y down); undistorted when the camera file has distortion"));
        V d = V::obj(); for (int k = 0; k < 6; ++k) d.set(LAYERS[k], V::str(DESC[k])); linesDoc.set("layers", d);
        linesDoc.set("source", V::str("zlreg source: the 2D annotation files of the frames")); linesDoc.set("frames", V::obj()); }
    V dom; try { dom = pj::parse(readAll(root + "/rules/dom_" + set + ".json")); } catch (...) {
        dom = V::obj(); dom.set("note", V::str("dominant-zone rule: argmax of the label_gt pixel counts of zones 0-4 (aR, aL, pR, pC, pL); aR/pR/pC -> RF, aL/pL -> LF")); dom.set("frames", V::obj()); }
    V report = V::obj(); report.set("camera", V::str(camF)); report.set("model", V::str(model)); report.set("labels", V::str(labels)); V rf = V::obj();
    std::string stems;
    for (size_t i = 0; i < fr.size(); ++i) {
        char f6[16]; std::snprintf(f6, sizeof f6, "%06zu", i); const std::string key = pt + "/" + f6, fd = pd + "/" + f6;
        cv::Mat img = cv::imread(fr[i].image, cv::IMREAD_COLOR);
        if (img.empty()) return fail("cannot read the image " + fr[i].image);
        if (img.cols == 3840 && img.rows == 2160) cv::resize(img, img, cv::Size(1920, 1080), 0, 0, cv::INTER_AREA);   // as patient 3 of the paper
        const int W = img.cols, H = img.rows;
        const double s = cam.distorted && cam.width > 0 ? W / cam.width : 1.0;
        cv::Mat K = (cv::Mat_<double>(3, 3) << cam.fx * s, 0, cam.cx * s, 0, cam.fy * s, cam.cy * s, 0, 0, 1), D(1, 5, CV_64F, cam.dist);
        cv::Mat m1, m2; if (cam.distorted) cv::initUndistortRectifyMap(K, D, cv::Mat(), K, cv::Size(W, H), CV_32FC1, m1, m2);
        fs::create_directories(fd);
        cv::Mat rgb; if (cam.distorted) cv::remap(img, rgb, m1, m2, cv::INTER_LINEAR); else rgb = img;
        if (!cv::imwrite(fd + "/rgb.png", rgb)) return fail("cannot write " + fd + "/rgb.png");
        writeAll(fd + "/K.txt", fmt6(K.at<double>(0, 0)) + " " + fmt6(K.at<double>(1, 1)) + " " + fmt6(K.at<double>(0, 2)) + " " + fmt6(K.at<double>(1, 2)) + " " +
                                std::to_string(W) + " " + std::to_string(H) + "\n");
        V rep = V::obj(); rep.set("image", V::str(fr[i].image)); rep.set("size", V::str(std::to_string(W) + " x " + std::to_string(H)));
        // the 2D annotation: zones and lines
        V lf = V::obj(); long cnt[5] = {0, 0, 0, 0, 0};
        if (!fr[i].ann.empty()) {
            V a; try { a = pj::parse(readAll(fr[i].ann)); } catch (const std::exception& e) { return fail("cannot read the 2D annotation " + fr[i].ann + ": " + e.what()); }
            const V* zr = a.get("zone_rle"); if (!zr) return fail("no zone_rle in " + fr[i].ann);
            std::vector<uint8_t> z = unrle(*zr, W, H, err); if (z.empty()) return fail(fr[i].ann + ": " + err);
            cv::Mat zone(H, W, CV_8U, z.data()), zu;
            if (cam.distorted) cv::remap(zone, zu, m1, m2, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(255)); else zu = zone.clone();
            cv::Mat mk = (zu <= 5) / 255 * 255;
            if (!cv::imwrite(fd + "/label_gt.png", zu) || !cv::imwrite(fd + "/mask.png", mk)) return fail("cannot write the labels of " + key);
            for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { const int v = zu.at<uint8_t>(y, x); if (v < 5) ++cnt[v]; }
            const V* L = a.get("lines");
            for (const char* name : BANDS) {
                const V* st = L ? L->get(name) : nullptr;
                V lines = V::arr();
                if (st) if (const V* ls = st->get("lines")) for (const V& line : ls->a) {
                    if (line.a.size() < 2) continue;
                    std::vector<cv::Point2d> P; for (const V& q : line.a) P.emplace_back(q.a[0].num(), q.a[1].num());
                    std::vector<cv::Point2d> U; if (cam.distorted) cv::undistortPoints(P, U, K, D, cv::noArray(), K); else U = P;
                    V l = V::arr(); for (const auto& u : U) { V q = V::arr(); q.a.push_back(V::number(cam.distorted ? rint3(u.x) : u.x)); q.a.push_back(V::number(cam.distorted ? rint3(u.y) : u.y)); l.a.push_back(q); }
                    lines.a.push_back(l);
                }
                bool absent = lines.a.empty(); if (st) if (const V* ab = st->get("absent")) if (ab->t == V::Bool) absent = ab->b;
                V o = V::obj(); o.set("absent", V::boolean(absent)); o.set("lines", lines); lf.set(name, o);
            }
            rep.set("annotation", V::str(fr[i].ann));
        } else {   // no 2D annotation: no liver label, no lines
            cv::Mat zu(H, W, CV_8U, cv::Scalar(255)), mk(H, W, CV_8U, cv::Scalar(0));
            cv::imwrite(fd + "/label_gt.png", zu); cv::imwrite(fd + "/mask.png", mk);
            for (const char* name : BANDS) { V o = V::obj(); o.set("absent", V::boolean(true)); o.set("lines", V::arr()); lf.set(name, o); }
        }
        V layers = V::obj(); for (const char* n : LAYERS) { if (std::strcmp(n, "gb") == 0) { V o = V::obj(); o.set("absent", V::boolean(true)); o.set("lines", V::arr()); layers.set(n, o); } else layers.set(n, *lf.get(n)); }
        V frames = *linesDoc.get("frames"); frames.set(key, layers); linesDoc.set("frames", frames);
        // the dominant-zone rule (python/dom_rule.py): the zone with the most pixels among 0-4, the first one on a tie
        int d = 0; for (int k = 1; k < 5; ++k) if (cnt[k] > cnt[d]) d = k;
        static const char* NAMES[5] = {"aR", "aL", "pR", "pC", "pL"};
        V dr = V::obj(); dr.set("dominant", V::str(NAMES[d])); V ca = V::arr(); for (int k = 0; k < 5; ++k) ca.a.push_back(V::integer(cnt[k])); dr.set("counts", ca);
        dr.set("layers", V::str(d == 0 || d == 2 || d == 3 ? "RF" : "LF"));
        V dfr = *dom.get("frames"); dfr.set(key, dr); dom.set("frames", dfr);
        // the depth, as given (depth_metric.bin: "DEPT", width, height, then float32 metres)
        if (!fr[i].depth.empty()) {
            const std::string b = readAll(fr[i].depth); uint32_t h[4] = {0, 0, 0, 0}; if (b.size() >= 16) std::memcpy(h, b.data(), 16);
            if (h[0] != 0x44455054u) return fail("not a depth_metric.bin (DEPT): " + fr[i].depth);
            if ((int)h[1] != W || (int)h[2] != H) return fail("the depth is " + std::to_string(h[1]) + " x " + std::to_string(h[2]) + ", the image " + std::to_string(W) + " x " + std::to_string(H) + ": " + fr[i].depth);
            writeAll(root + "/depth/" + set + "/" + key + "/depth_metric.bin", b); rep.set("depth", V::str(fr[i].depth));
        }
        rf.set(key, rep); stems += std::string(f6) + "\n";
        std::printf("%s: %d x %d%s%s%s\n", key.c_str(), W, H, cam.distorted ? ", undistorted" : "", fr[i].ann.empty() ? ", no 2D annotation" : "", fr[i].depth.empty() ? ", no depth" : "");
    }
    writeAll(pd + "/frame_stems.txt", stems);
    writeAll(root + "/inputs/" + set + "/lines.json", pj::dump(linesDoc, 1, false) + "\n");
    writeAll(root + "/rules/dom_" + set + ".json", pj::dump(dom, 1, false) + "\n");
    report.set("frames", rf); writeAll(root + "/source_" + set + "_" + pt + ".json", pj::dump(report, 1, false) + "\n");
    std::printf("input set %s, patient %s: %zu frames -> %s\n", set.c_str(), pt.c_str(), fr.size(), ds.c_str());
    return 0;
}
