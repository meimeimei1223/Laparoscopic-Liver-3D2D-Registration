#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int reg_main(int argc, char** argv);
int p2_stl_main(int argc, char** argv);
#ifdef P2_WITH_FEM
extern "C" __declspec(dllimport) int p2bcf_main(int argc, char** argv);
#endif
#ifdef P2_WITH_FEM
extern "C" __declspec(dllimport) int p2mesh_main(int argc, char** argv);
#endif
#ifdef P2_WITH_FEM
extern "C" __declspec(dllimport) int p2bcfprep_main(int argc, char** argv);
#endif
extern "C" __declspec(dllimport) int p2view_main(int argc, char** argv);
int p2_init_main(int argc, char** argv);
int p2_row_main(int argc, char** argv);
int zl_source_main(int argc, char** argv);
int p2_gui_main(int argc, char** argv);
int zl_gui_main(int argc, char** argv);

static int usage() {
    std::fprintf(stderr,
        "zlreg.exe <command> ...\n"
        "  reg <arguments>    registration of one frame (S1 or V arm); \"zlreg reg\" lists the arguments\n"
        "  row ag|reg ...     the row runner of the paper: group scale a_g, then the registration of one frame\n"
        "  source --root <folder> --set <name> --pt <patient> --camera ... --model ... --labels ... --image ... [--annotation ...] [--depth ...]\n"
        "                     an input set from single files (frame image, camera, model and 3D annotation, 2D annotation, depth)\n"
        "  init model|render|view|score|select ...   initial pose (render needs OpenGL 4.5)\n"
        "  stl --pose <json> --frame <f6> --tumor <tumor.obj> --out <file.stl> [--deformed <txt>]   tumour STL of one frame\n"
        "  view inputs|cloud|model|pose|gif ...   preview images\n"
        "  gui                graphical interface\n"
#ifdef P2_WITH_FEM
        "  mesh ... | bcfprep ... | bcf-fem ...   FEM steps (only when built with the optional FEM module)\n"
#endif
        "  version            build facts\n"
        );
    return 2;
}

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    const std::string cmd = argv[1];
    if (cmd == "reg") {
        for (int i = 2; i < argc; ++i)
            if (std::strcmp(argv[i], "--eval-dir") == 0) { std::fprintf(stderr, "zlreg reg: --eval-dir is not allowed (no GT, no TRE)\n"); return 2; }
        static char run3[] = "--run3";
        std::vector<char*> a;
        a.push_back(argv[0]);
        a.push_back(run3);
        for (int i = 2; i < argc; ++i) a.push_back(argv[i]);
        a.push_back(nullptr);
        return reg_main((int)a.size() - 1, a.data());
    }
    if (cmd == "stl") return p2_stl_main(argc - 2, argv + 2);

#ifdef P2_WITH_FEM
    if (cmd == "mesh") return p2mesh_main(argc - 1, argv + 1);
#endif
#ifdef P2_WITH_FEM
    if (cmd == "bcfprep") return p2bcfprep_main(argc - 1, argv + 1);
#endif
    if (cmd == "view") return p2view_main(argc - 1, argv + 1);
    if (cmd == "init") return p2_init_main(argc - 1, argv + 1);
    if (cmd == "row") return p2_row_main(argc - 1, argv + 1);
    if (cmd == "source") return zl_source_main(argc - 1, argv + 1);
    if (cmd == "gui") { for (int i = 2; i < argc; ++i) if (std::strcmp(argv[i], "--classic") == 0 || std::strcmp(argv[i], "--auto") == 0) return p2_gui_main(argc - 1, argv + 1);
                        return zl_gui_main(argc - 1, argv + 1); }
#ifdef P2_WITH_FEM
    if (cmd == "bcf-fem") { std::vector<char*> a; a.push_back(argv[0]); for (int i = 2; i < argc; ++i) a.push_back(argv[i]); a.push_back(nullptr);
                            return p2bcf_main((int)a.size() - 1, a.data()); }
#endif
    if (cmd == "version") {
        std::printf("zlreg  _MSC_FULL_VER %d  _MSVC_LANG %ld  built %s %s\n", _MSC_FULL_VER, (long)_MSVC_LANG, __DATE__, __TIME__);
        return 0;
    }
    return usage();
}
