#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/core/utility.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace p2init {
int main_init(int argc, char** argv);
int template_view(const std::string& modelPath, const std::string& tplPath, int id, const std::string& frameDir, int8_t* reg128, uint8_t* bits128,
                  double* box3, int* status, uint8_t* map, int mapCap, int* Wo, int* Ho, double* head15);
}

// GUI helper (read only): one template as init-score saw it for one frame; see p2init::template_view. Returns 0, or 1 with err set.
extern "C" __declspec(dllexport) int p2init_template_view(const char* modelPath, const char* tplPath, int id, const char* frameDir, int8_t* reg128,
                                                          uint8_t* bits128, double* box3, int* status, uint8_t* map, int mapCap, int* W, int* H,
                                                          double* head15, char* err, int errCap) {
    try {
        cv::setNumThreads(1);
        return p2init::template_view(modelPath, tplPath, id, frameDir, reg128, bits128, box3, status, map, mapCap, W, H, head15);
    } catch (const std::exception& e) {
        if (err && errCap > 0) { std::strncpy(err, e.what(), (size_t)errCap - 1); err[errCap - 1] = 0; }
        return 1;
    }
}

extern "C" __declspec(dllexport) int p2init_main(int argc, char** argv) {
    try {
        _putenv_s("OPENCV_OPENCL_RUNTIME", "disabled");
        cv::ocl::setUseOpenCL(false);
        cv::setNumThreads(1);
        if (argc > 1 && std::strncmp(argv[1], "init-", 5) == 0) { cv::setNumThreads(1); return p2init::main_init(argc, argv); }
        std::fprintf(stderr, "p2init: unknown subcommand %s\n", argc > 1 ? argv[1] : "(none)");
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "p2init error: %s\n", e.what());
        return 1;
    }
}
