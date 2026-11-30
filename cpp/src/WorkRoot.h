#pragma once
#include <cstdlib>
#include <string>

#ifndef CMDR_PROJECT_ROOT
#define CMDR_PROJECT_ROOT "."
#endif

// The work root (inputs, configs, outputs): the ZLREG_WORK_ROOT environment variable when it is set, else the folder given to CMake.
inline std::string p2WorkRoot() {
    const char* e = std::getenv("ZLREG_WORK_ROOT");
    return (e && *e) ? std::string(e) : std::string(CMDR_PROJECT_ROOT);
}
