#include "Stage1Logic.h"
#include <regex>
#include <chrono>
#include <thread>
#include <cmath>
#include <limits>
#include <filesystem>
#include <tlhelp32.h>

namespace fs = std::filesystem;

namespace cm {

const std::string& RefLog::field(int i) const {
    static const std::string empty;
    switch (i) {
        case 0: return batch_line;   case 1: return fg_pixels;    case 2: return depth_range;  case 3: return masked_mesh;
        case 4: return label_px;     case 5: return liver_labels; case 6: return cleanup_comp; case 7: return target_kept;
        case 8: return prealign;     case 9: return initrot;      case 10: return voxel_tgt;   case 11: return voxel_src1;
        case 12: return hardgate;    case 13: return tumor_export; default: return empty;
    }
}


namespace {
struct LogRx {

    std::regex batch{R"(\[Batch\] patient=.*?(model=\d+ quad=\S+ orient=\d+ .*)$)"};
    std::regex fg{R"(Loaded mask: (\d+) foreground pixels)"};
    std::regex depth{R"(\[DA3\] Depth range \(metric\): ([\d.eE+-]+ \.\. [\d.eE+-]+))"};
    std::regex mesh{R"(\[obj\] Masked mesh: (\d+) verts, (\d+) tris)"};
    std::regex labelPx{R"(\[LabelMap\] loaded .*?(0:\d+\s+1:\d+.*?unlabeled:\d+))"};
    std::regex liver{R"(\[ManualLabel\] loaded .*?liver_labels\.txt\s+(n=\d+.*)$)"};
    std::regex initrot{R"(\[InitRot\] applied: preset=(\S+)\s+mask=\S+ \(0x[0-9a-f]\)\s+scale=([\d.]+)\s+t_pos=\(([^)]*)\)\s+d_lr=\[([^\]]*)\]\s+d_cc=\[([^\]]*)\])"};
    std::regex voxTgt{R"(voxel tgt \((\d+)->(\d+)\))"};
    std::regex voxSrc{R"(voxel src \((\d+)->(\d+)\))"};
    std::regex hardgate{R"(HARD GATE budget: keep=(\d+)\s+drop_unlabelled=(\d+)\s+drop_no_src_class=(\d+))"};
    std::regex tumor{R"(\[TumorExport\] liverDiam=aabb\s+num=(\S+)\s+den=(\S+)\s+SCALE=(\S+))"};
    std::regex done{R"((\[Batch\] DONE))"};

    std::regex cleanup{R"(\[MeshCleanup\]\s+isolated comp : (\d+)\s+\((\d+) components? found, (\d+) kept)"};
    std::regex target{R"(\[extractTargetFromOBJ\] kept=(\d+)\s+z_filtered=(\d+)\s+out_of_frame=(\d+)\s+out_of_mask=(\d+)\s+\(total=(\d+), normals=\S+, instDist=\S+, labels=(\S+)\))"};
    std::regex prealign{R"(\[prealignSourceToTarget\] s=([\d.]+)\s+\(srcDiag=([\d.]+) -> tgtDiag=([\d.]+)\)\s+srcCenter=\(([^)]*)\) tgtCenter=\(([^)]*)\))"};

    std::regex best{R"(\[Ctrl\+G\] Best: (\S+) -> (\S+) \(delta=(\S+)\)\s+best_run=(\S+)\s+total_gens=(\d+))"};

    std::regex prepK{R"(\[Prep\] .*K=([\d.eE+-]+),([\d.eE+-]+),([\d.eE+-]+),([\d.eE+-]+),(\d+),(\d+))"};
    std::regex cwd{R"rx(Current working directory: "(.*)")rx"};
};
const LogRx& rx() { static LogRx r; return r; }
}

std::string logFileName(int seed, const std::string& patient, int frame) { return fmt("A_ep1_G100auto_s%d_%s_f%d.log", seed, patient.c_str(), frame); }

}
