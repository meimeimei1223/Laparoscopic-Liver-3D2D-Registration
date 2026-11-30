#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace cmdr {
namespace ordalign {

inline void resample2(const double* P, size_t n, double step, std::vector<double>& out)
{
    if (n == 0) return;
    out.push_back(P[0]); out.push_back(P[1]);
    double carry = 0;
    for (size_t k = 1; k < n; ++k) {
        const double ax = P[(k - 1) * 2], ay = P[(k - 1) * 2 + 1], bx = P[k * 2], by = P[k * 2 + 1];
        const double L = std::sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
        double s = step - carry;
        while (s <= L) { const double u = L > 0 ? s / L : 0.0; out.push_back(ax + u * (bx - ax)); out.push_back(ay + u * (by - ay)); s += step; }
        carry = L - (s - step);
    }
}

inline double alignCost(const double* H, int n, const double* M, int m, bool rev, double tau2, std::vector<int>* back)
{
    auto mp = [&](int j) { return rev ? M + (size_t)(m - 1 - j) * 2 : M + (size_t)j * 2; };
    if (!back) {
        thread_local std::vector<double> a, b;
        a.assign((size_t)m + 1, 0.0); b.assign((size_t)m + 1, 0.0);
        for (int i = 1; i <= n; ++i) {
            const double hx = H[(size_t)(i - 1) * 2], hy = H[(size_t)(i - 1) * 2 + 1];
            b[0] = a[0] + tau2;
            for (int j = 1; j <= m; ++j) {
                const double* q = mp(j - 1); const double dx = hx - q[0], dy = hy - q[1];
                double v = a[(size_t)j - 1] + (dx * dx + dy * dy);
                const double sk = a[(size_t)j] + tau2; if (sk < v) v = sk;
                if (b[(size_t)j - 1] < v) v = b[(size_t)j - 1];
                b[(size_t)j] = v;
            }
            a.swap(b);
        }
        double best = a[0]; for (int j = 1; j <= m; ++j) if (a[(size_t)j] < best) best = a[(size_t)j];
        return best;
    }
    std::vector<double> D((size_t)(n + 1) * (m + 1), 0.0); std::vector<uint8_t> B((size_t)(n + 1) * (m + 1), 0);
    auto at = [&](int i, int j) -> double& { return D[(size_t)i * (m + 1) + j]; };
    for (int i = 1; i <= n; ++i) {
        const double hx = H[(size_t)(i - 1) * 2], hy = H[(size_t)(i - 1) * 2 + 1];
        at(i, 0) = at(i - 1, 0) + tau2; B[(size_t)i * (m + 1)] = 1;
        for (int j = 1; j <= m; ++j) {
            const double* q = mp(j - 1); const double dx = hx - q[0], dy = hy - q[1];
            double v = at(i - 1, j - 1) + (dx * dx + dy * dy); uint8_t k = 0;
            const double sk = at(i - 1, j) + tau2; if (sk < v) { v = sk; k = 1; }
            if (at(i, j - 1) < v) { v = at(i, j - 1); k = 2; }
            at(i, j) = v; B[(size_t)i * (m + 1) + j] = k;
        }
    }
    int j = 0; for (int jj = 1; jj <= m; ++jj) if (at(n, jj) < at(n, j)) j = jj;
    const double best = at(n, j);
    back->assign((size_t)n, -1);
    int i = n;
    while (i > 0) {
        const uint8_t k = j == 0 ? (uint8_t)1 : B[(size_t)i * (m + 1) + j];
        if (k == 1) --i;
        else if (k == 0) { (*back)[(size_t)i - 1] = rev ? m - j : j - 1; --i; --j; }
        else --j;
    }
    return best;
}

}
}
