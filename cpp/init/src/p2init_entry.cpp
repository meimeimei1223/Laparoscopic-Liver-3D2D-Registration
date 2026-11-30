#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/core/utility.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace p2init { int main_init(int argc, char** argv); }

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
