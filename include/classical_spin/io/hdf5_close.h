#pragma once
#include <cstdio>

/// Called by the writers' destructors, which must not throw: a failed close can lose the last data.
inline void hdf5_close_failed(const char* writer) {
    std::fprintf(stderr, "Warning: %s could not close its HDF5 file; the last data may be missing from it\n", writer);
}
