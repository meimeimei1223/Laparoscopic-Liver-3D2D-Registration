#include "Common.h"
#include "MiniJson.h"
#include "mCutMesh.h"
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>
using namespace cm;

int p2_stl_main(int argc, char** argv);


int p2_stl_main(int argc, char** argv) {
    std::string poseJson, frame, tumor, out, deformed;
    for (int i = 0; i < argc; ++i) {
        const std::string s = argv[i];
        auto need = [&](const char* what) -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "stl: %s needs a value\n", what); std::exit(2); } return argv[++i]; };
        if (s == "--pose") poseJson = need("--pose");
        else if (s == "--frame") frame = need("--frame");
        else if (s == "--tumor") tumor = need("--tumor");
        else if (s == "--out") out = need("--out");
        else if (s == "--deformed") deformed = need("--deformed");
        else { std::fprintf(stderr, "stl: unknown argument %s\n", s.c_str()); return 2; }
    }
    if (poseJson.empty() || frame.size() != 6 || tumor.empty() || out.empty()) { std::fprintf(stderr, "usage: p2reg stl --pose <json> --frame <f6> --tumor <tumor.obj> --out <file.stl>\n"); return 2; }
    std::string txt;
    if (!readTextFile(poseJson, txt)) { std::fprintf(stderr, "stl: cannot read %s\n", poseJson.c_str()); return 3; }
    JsonValue jv;
    try { jv = JsonParser::parse(txt); } catch (const std::exception& e) { std::fprintf(stderr, "stl: JSON %s: %s\n", poseJson.c_str(), e.what()); return 3; }
    const JsonValue& c = jv["frames"][frame][(size_t)0];
    const JsonValue& Rj = c["R"]; const JsonValue& tj = c["t"];
    if (Rj.size() != 3 || tj.size() != 3) { std::fprintf(stderr, "stl: no frames[%s][0] R / t in %s\n", frame.c_str(), poseJson.c_str()); return 3; }
    double R[3][3], t[3];
    for (int r = 0; r < 3; ++r) { t[r] = tj[(size_t)r].asNum(); for (int k = 0; k < 3; ++k) R[r][k] = Rj[(size_t)r][(size_t)k].asNum(); }
    Mesh m;
    if (!loadObj(tumor, m) || m.nF() == 0) { std::fprintf(stderr, "stl: cannot read %s\n", tumor.c_str()); return 3; }
    if (!deformed.empty()) {

        std::ifstream df(deformed, std::ios::binary); std::string ln; size_t n = 0;
        if (!df) { std::fprintf(stderr, "stl: cannot read %s", deformed.c_str()); std::fputc(10, stderr); return 3; }
        while (std::getline(df, ln)) {
            if (!ln.empty() && ln.back() == 13) ln.pop_back();
            if (ln.empty() || ln[0] == 35) continue;
            std::vector<std::string> f; size_t a = 0;
            while (true) { const size_t b = ln.find(9, a); f.push_back(ln.substr(a, b == std::string::npos ? std::string::npos : b - a)); if (b == std::string::npos) break; a = b + 1; }
            if (f.size() < 6 || n >= m.nV()) { std::fprintf(stderr, "stl: bad deformed row in %s", deformed.c_str()); std::fputc(10, stderr); return 3; }
            for (int k = 0; k < 3; ++k) { double v = 0; const auto r = std::from_chars(f[3 + k].data(), f[3 + k].data() + f[3 + k].size(), v);
                if (r.ec != std::errc()) { std::fprintf(stderr, "stl: bad number in %s", deformed.c_str()); std::fputc(10, stderr); return 3; } m.Vd[n * 3 + k] = v; }
            ++n;
        }
        if (n != m.nV()) { std::fprintf(stderr, "stl: %s has %zu rows, tumor.obj %zu vertices", deformed.c_str(), n, m.nV()); std::fputc(10, stderr); return 3; }
    }
    mCutMesh s;
    s.mVertices.reserve(m.nV() * 3);
    for (size_t i = 0; i < m.nV(); ++i) {
        const double* p = &m.Vd[i * 3];

        auto row = [&](int r) { double acc = std::fma(p[0], R[r][0], +0.0); acc = std::fma(p[1], R[r][1], acc); acc = std::fma(p[2], R[r][2], acc); return acc + t[r]; };
        const double x = row(0), y = row(1), z = row(2);
        const glm::vec3 g = cvToGl(x, y, z);
        s.mVertices.push_back(g.x); s.mVertices.push_back(g.y); s.mVertices.push_back(g.z);
    }
    s.mIndices.assign(m.F.begin(), m.F.end());
    if (!s.exportStlFile(out)) { std::fprintf(stderr, "stl: cannot write %s\n", out.c_str()); return 4; }
    std::printf("stl: %s frame %s: %zu vertices, %zu triangles -> %s\n", poseJson.c_str(), frame.c_str(), m.nV(), m.nF(), out.c_str());
    return 0;
}
