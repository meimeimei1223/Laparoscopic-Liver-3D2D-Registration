#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#undef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#undef STB_IMAGE_WRITE_IMPLEMENTATION
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "imgui.h"
#include "Common.h"
#include "AppState.h"
#include "Stage3Cli.h"
#include "Stage3Rim.h"

using namespace cm;

struct Cli {
    bool bad = false; std::string badWhat;
    bool run3 = false; std::string pt = "echoPt3", arm = "S1", out3; int frame = 0, seed = 20260420, sessions = 100, threads = 24;
    std::string r4Dataset, r4Lines, r4Depth, initPoses, a0Only, viewMask, searchLog, searchGate;
    std::string lineMode = "3d", combine = "a", rimLayers = "RLF"; bool combineGiven = false, rimMerge = false, line3dVisible = true, gpu = false;
    bool cloudAgn = false, cloudDom = false; double aGroup = 0; long cmaSeedOffset = 0;
    bool sil3d = false, sil3dHand = false, sil3dDist2d = false; int silSide = -1;
};
static Cli parseCli(int argc, char** argv) {
    Cli c;
    auto need = [&](int& i, const char* name) -> const char* { if (i + 1 >= argc) { c.bad = true; c.badWhat = name; return ""; } return argv[++i]; };
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--run3") c.run3 = true;
        else if (s == "--pt") c.pt = need(i, "--pt");
        else if (s == "--frame") c.frame = std::atoi(need(i, "--frame"));
        else if (s == "--seed") c.seed = std::atoi(need(i, "--seed"));
        else if (s == "--sessions") { c.sessions = std::atoi(need(i, "--sessions")); if (c.sessions <= 0) { c.bad = true; c.badWhat = "--sessions N (>0)"; } }
        else if (s == "--threads") { c.threads = std::atoi(need(i, "--threads")); if (c.threads <= 0) { c.bad = true; c.badWhat = "--threads N (>0)"; } }
        else if (s == "--arm") { c.arm = need(i, "--arm"); if (c.arm != "S1" && c.arm != "S0mm" && c.arm != "S2") { c.bad = true; c.badWhat = "--arm S1|S0mm|S2"; } }
        else if (s == "--out") c.out3 = need(i, "--out");
        else if (s == "--dataset") c.r4Dataset = need(i, "--dataset");
        else if (s == "--lines") c.r4Lines = need(i, "--lines");
        else if (s == "--depth-dir") c.r4Depth = need(i, "--depth-dir");
        else if (s == "--init-poses") c.initPoses = need(i, "--init-poses");
        else if (s == "--line-mode") { c.lineMode = need(i, "--line-mode"); if (c.lineMode != "2d" && c.lineMode != "3d") { c.bad = true; c.badWhat = "--line-mode 2d|3d"; } }
        else if (s == "--combine") { c.combine = need(i, "--combine"); c.combineGiven = true; if (c.combine != "a" && c.combine != "b" && c.combine != "sum3d" && c.combine != "line") { c.bad = true; c.badWhat = "--combine a|b|sum3d|line"; }     }
        else if (s == "--rim-merge") { const std::string v = need(i, "--rim-merge"); if (v != "0" && v != "1") { c.bad = true; c.badWhat = "--rim-merge 0|1"; } c.rimMerge = v == "1"; }
        else if (s == "--rim-layers") { const std::string v = need(i, "--rim-layers"); bool okv = !v.empty(); std::string t; for (char ch : std::string("RLF")) if (v.find(ch) != std::string::npos) t += ch; for (char ch : v) if (ch != 'R' && ch != 'L' && ch != 'F' && ch != 'G') okv = false; if (!okv || t.empty()) { c.bad = true; c.badWhat = "--rim-layers: a combination of R, L, F (e.g. RLF, RL); the gallbladder G can only be added (e.g. RLFG)"; } if (v.find('G') != std::string::npos) t += 'G'; c.rimLayers = t; }
        else if (s == "--line3d-visible") { const std::string v = need(i, "--line3d-visible"); if (v != "0" && v != "1") { c.bad = true; c.badWhat = "--line3d-visible 0|1"; } c.line3dVisible = v == "1"; }
        else if (s == "--gpu") c.gpu = true;
        else if (s == "--cloud-agnostic") { const std::string v = need(i, "--cloud-agnostic 0|1"); if (v != "0" && v != "1") { c.bad = true; c.badWhat = "--cloud-agnostic 0|1"; } c.cloudAgn = v == "1"; }
        else if (s == "--cloud-dominant") { const std::string v = need(i, "--cloud-dominant 0|1"); if (v != "0" && v != "1") { c.bad = true; c.badWhat = "--cloud-dominant 0|1"; } c.cloudDom = v == "1"; }
        else if (s == "--search-log") c.searchLog = need(i, "--search-log <dir>");
        else if (s == "--search-gate") c.searchGate = need(i, "--search-gate <dir>");
        else if (s == "--a-group") { c.aGroup = std::atof(need(i, "--a-group")); if (!(c.aGroup > 0)) { c.bad = true; c.badWhat = "--a-group <mm/m > 0>"; } }
        else if (s == "--a0-only") c.a0Only = need(i, "--a0-only");
        else if (s == "--view-mask") c.viewMask = need(i, "--view-mask");
        else if (s == "--cma-seed-offset") c.cmaSeedOffset = std::atol(need(i, "--cma-seed-offset"));
        else if (s == "--sil3d") { const std::string v = need(i, "--sil3d"); if (v != "0" && v != "1") { c.bad = true; c.badWhat = "--sil3d 0|1"; } c.sil3d = v == "1"; }
        else if (s == "--sil3d-input") { const std::string v = need(i, "--sil3d-input"); if (v != "mask" && v != "hand") { c.bad = true; c.badWhat = "--sil3d-input mask|hand"; } c.sil3dHand = v == "hand"; }
        else if (s == "--sil3d-dist") { const std::string v = need(i, "--sil3d-dist"); if (v != "3d" && v != "2d") { c.bad = true; c.badWhat = "--sil3d-dist 3d|2d"; } c.sil3dDist2d = v == "2d"; }
        else if (s == "--sil3d-side") { const std::string v = need(i, "--sil3d-side R|L"); if (v != "R" && v != "L") { c.bad = true; c.badWhat = "--sil3d-side R|L"; } c.silSide = v == "R" ? 0 : 1; }
        else { c.bad = true; c.badWhat = s; }
    }
    return c;
}

static void usage() {
    std::printf("zlreg reg --pt <patient> --frame <n> --seed <s> --sessions <n> --dataset <dir> --lines <json> --depth-dir <dir>\n"
                "          --init-poses <json> --out <dir> --arm S1|S2 [--threads <n>] [--a-group <a_g>] [--view-mask <png>]\n"
                "          [--line-mode 3d --combine sum3d --rim-merge 0 --rim-layers <RLF> --line3d-visible 1 --gpu]\n"
                "          [--cloud-agnostic 0|1] [--cloud-dominant 0|1] [--cma-seed-offset <n>] [--a0-only <json>]\n"
                "          [--sil3d 1 --sil3d-input hand --sil3d-dist 2d --sil3d-side R|L]\n");
}

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    const Cli cli = parseCli(argc, argv);
    if (cli.bad) { std::fprintf(stderr, "invalid argument: %s\n", cli.badWhat.c_str()); usage(); return 2; }
    if (cli.run3) {
        if (cli.out3.empty()) { std::fprintf(stderr, "--run3 needs --out <dir>\n"); usage(); return 2; }
        if (cli.r4Dataset.empty() || cli.r4Lines.empty() || cli.r4Depth.empty() || cli.initPoses.empty()) { std::fprintf(stderr, "--dataset, --lines, --depth-dir and --init-poses are required\n"); usage(); return 2; }
        Run3Args ra; ra.pt = cli.pt; ra.frame = cli.frame; ra.seed = cli.seed; ra.arm = cli.arm; ra.sessions = cli.sessions; ra.threads = cli.threads; ra.outDir = cli.out3; ra.source = "cache"; ra.verbose = false;
        ra.combine = cli.combine; ra.rimR = 5.0; ra.rimMerge = cli.rimMerge; ra.rimLayers = cli.rimLayers;
        ra.line3dEval = "";
        ra.gpu = cli.gpu; ra.line3dCheck = ""; ra.checkN = 200;
        ra.checkRotDeg = 10.0; ra.checkTransMm = 20.0; ra.checkScale = 0.10;
        ra.sil3d = cli.sil3d; ra.sil3dDepth = "inner10"; ra.sil3dEval = "";
        ra.sil3dCheck = "";
        ra.sil3dModel = "outline";
        ra.sil3dRimR = 30.0; ra.sil3dRimL = 5.0; ra.sil3dBack = true;
        ra.sil3dHand = cli.sil3dHand;
        ra.sil3dFov = false; ra.sil3dDist2d = cli.sil3dDist2d;
        ra.initPoses = cli.initPoses; ra.searchLog = cli.searchLog; ra.searchGate = cli.searchGate;
        ra.aGroup = (float)cli.aGroup; ra.a0Only = cli.a0Only; ra.viewMask = cli.viewMask; ra.cmaSeedOffset = (uint32_t)cli.cmaSeedOffset;
        ra.r4Dataset = cli.r4Dataset; ra.r4Lines = cli.r4Lines; ra.r4DepthDir = cli.r4Depth; ra.r4EvalDir = ""; ra.r4NoTre = false;
        ra.optimiseScale = true; ra.a0Fixed = 0.0f; ra.scaleRangeLo = 0.0f; ra.scaleRangeHi = 0.0f; ra.scalePriorKappa = 0.0f; ra.cloudDominant = cli.cloudDom; ra.cloudClasses = ""; ra.cloudAgnostic = cli.cloudAgn; ra.sil3dSide = cli.silSide; ra.line3dMute = false;
        ra.line3dVisible = cli.line3dVisible;
        ra.line3dVisSentinel = true; ra.line3dVisMinCount = true;
        ra.line3dOrder = false; ra.line3dOrderStepPx = 5.0; ra.line3dOrderTauPx = 100.0; ra.sil3dOrder = false;
        ra.line3dCross = false; ra.line3dCrossDPx = 20.0; ra.line3dCrossWMm = 20.0; ra.line3dCrossVis = true;
        ra.lineMode = cli.lineMode; if (!cli.combineGiven) ra.combine = cli.lineMode == "3d" ? "sum3d" : "a";
        rimKernelCli3().kernel = 0; rimKernelCli3().sFullPx = 100.0;
        return run3(ra);
    }
    usage();
    return 2;
}
