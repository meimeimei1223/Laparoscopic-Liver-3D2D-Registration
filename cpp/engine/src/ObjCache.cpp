#include "engine/ObjCache.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <string>
#ifdef _WIN32
#include <process.h>
#define CMDR_GETPID _getpid
#else
#include <unistd.h>
#define CMDR_GETPID getpid
#endif

namespace cmdr {

namespace {
struct Fnv { uint64_t h = 1469598103934665603ull; void add(const void* p, size_t n) { const unsigned char* b = (const unsigned char*)p; for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; } } };
template <class T> void addv(Fnv& f, const T& v) { f.add(&v, sizeof v); }
const char kMagic[8] = {'C', 'M', 'O', 'B', 'J', 'C', '0', '2'};

template <class T> bool wr(std::ofstream& o, const std::vector<T>& v) { const uint64_t n = v.size(); o.write((const char*)&n, 8); o.write((const char*)v.data(), (std::streamsize)(n * sizeof(T))); return (bool)o; }
template <class T> bool rd(std::ifstream& i, std::vector<T>& v, uint64_t maxN) { uint64_t n = 0; i.read((char*)&n, 8); if (!i || n > maxN) return false; v.resize((size_t)n); i.read((char*)v.data(), (std::streamsize)(n * sizeof(T))); return (bool)i; }
template <class T> void addvec(Fnv& f, const std::vector<T>& v) { const uint64_t n = v.size(); f.add(&n, 8); f.add(v.data(), v.size() * sizeof(T)); }
template <class T> bool sameBytes(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0); }

#if defined(_MSC_VER)
const char kPlatform[] = "msvc";
#elif defined(__GNUC__)
const char kPlatform[] = "gcc";
#else
const char kPlatform[] = "other";
#endif
}

Mesh exportDepthToObjRoundtripCached(const DepthBin& depth, const std::vector<uint8_t>& mask255, const Intrinsics& K,
                                     const std::string& outObjPath, const Config& cfg, const std::string& cachePath,
                                     std::string* note)
{
    const char* e = std::getenv("CMDR_OBJ_CACHE");
    if ((e && std::strcmp(e, "0") == 0) || cachePath.empty()) { if (note) *note = "cache off"; return exportDepthToObjRoundtrip(depth, mask255, K, outObjPath, cfg); }
    Fnv f;
    f.add(kMagic, 8); f.add(kPlatform, sizeof kPlatform);
    addv(f, depth.width); addv(f, depth.height); f.add(depth.depth.data(), depth.depth.size() * sizeof(float));
    const uint64_t nm = mask255.size(); addv(f, nm); f.add(mask255.data(), mask255.size());
    addv(f, K.fx); addv(f, K.fy); addv(f, K.cx); addv(f, K.cy);
    addv(f, cfg.flipY); addv(f, cfg.skirtThreshold); addv(f, cfg.maskDilate);
    const uint64_t key = f.h;

    Mesh m;
    try {
        std::ifstream in(cachePath, std::ios::binary);
        char mg[8] = {}; uint64_t k = 0, ph = 0; int32_t nf = 0;
        const uint64_t maxN = (uint64_t)depth.width * depth.height * 18 + 64;
        if (in && in.read(mg, 8) && std::memcmp(mg, kMagic, 8) == 0 && in.read((char*)&k, 8) && k == key && in.read((char*)&ph, 8) && in.read((char*)&nf, 4)
            && rd(in, m.mVertices, maxN) && rd(in, m.mIndices, maxN) && rd(in, m.mTexCoords, maxN)) {
            Fnv pf; addvec(pf, m.mVertices); addvec(pf, m.mIndices); addvec(pf, m.mTexCoords); addv(pf, nf);
            if (pf.h == ph) {
                m.numFaces = nf; m.mColor = glm::vec3(0.7f, 0.7f, 0.7f);
                const char* ck = std::getenv("CMDR_OBJ_CACHE_CHECK");
                if (ck && std::strcmp(ck, "1") == 0) {
                    Mesh r = exportDepthToObjRoundtrip(depth, mask255, K, outObjPath, cfg);
                    const bool same = sameBytes(r.mVertices, m.mVertices) && sameBytes(r.mIndices, m.mIndices) && sameBytes(r.mTexCoords, m.mTexCoords) && r.numFaces == m.numFaces;
                    if (note) *note = same ? "cache hit (checked: identical)" : "cache hit (CHECK FAILED -> round trip used)";
                    return same ? m : r;
                }
                if (note) *note = "cache hit " + cachePath;
                return m;
            }
        }
    } catch (const std::bad_alloc&) { }
    m = Mesh();
    m = exportDepthToObjRoundtrip(depth, mask255, K, outObjPath, cfg);
    {
        const std::string tmp = cachePath + ".tmp" + std::to_string((long long)CMDR_GETPID());
        std::ofstream o(tmp, std::ios::binary);
        const int32_t nf = m.numFaces;
        Fnv pf; addvec(pf, m.mVertices); addvec(pf, m.mIndices); addvec(pf, m.mTexCoords); addv(pf, nf);
        o.write(kMagic, 8); o.write((const char*)&key, 8); o.write((const char*)&pf.h, 8); o.write((const char*)&nf, 4);
        const bool ok = wr(o, m.mVertices) && wr(o, m.mIndices) && wr(o, m.mTexCoords);
        o.close();
        bool moved = false;
        if (ok) {
            std::remove(cachePath.c_str());
            moved = std::rename(tmp.c_str(), cachePath.c_str()) == 0;
        }
        if (!moved) std::remove(tmp.c_str());
        if (note) *note = moved ? "cache written " + cachePath : "cache not written";
    }
    return m;
}

}
