// physics_test_util.h — minimal check harness shared by the tests in tests/.
//
// Each test compares the code against a result known independently of it
// (pure geometry, exactly known classical ground states) and returns a
// non-zero exit code if any check fails, so ctest reports it.
#pragma once

#include "classical_spin/core/unitcell.h"
#include "classical_spin/lattice/lattice.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace phys_test {

inline int& failures() { static int n = 0; return n; }

inline void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? " OK " : "FAIL", what.c_str());
    if (!ok) ++failures();
}

inline void check_close(double measured, double expected, double tol,
                        const std::string& what) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s: got %.10g, expected %.10g (tol %.1e)",
                  what.c_str(), measured, expected, tol);
    check(std::abs(measured - expected) <= tol, buf);
}

inline int finish(const char* suite) {
    if (failures() == 0) {
        std::printf("\n%s: all checks passed\n", suite);
        return 0;
    }
    std::printf("\n%s: %d check(s) FAILED\n", suite, failures());
    return 1;
}

}  // namespace phys_test
