/**
 * support_query.cpp — `spin_solver --support MODEL.json`: which tasks this
 * code can run for a spin_model/1 file, as one `support/1` JSON document
 * (docs/SPIN_MODEL.md, "Asking before running").
 *
 * The answer comes from the code path of a real run: read_model_file and
 * model_hash (as run_info.txt), classical_limit and spin_model_mode_refusal
 * (as make_lattice). A "cannot" carries the run's own refusal sentences, so
 * the answer and a run cannot disagree (tests/test_support_query.cpp checks
 * this end to end).
 *
 * Tasks (the six of support/1):
 *   ground_state    the classical ground state, by simulated annealing
 *   thermodynamics  energy, heat capacity, ... against T, by parallel tempering
 *   classical_order ordering, ordering temperature, by parallel tempering
 *   dynamics        S(q, w) from Landau-Lifshitz molecular dynamics
 *   spectrum, quench  never: they need quantum energy levels or quantum time
 *                   evolution.
 */

#include "spin_solver_runners.h"

#include "classical_spin/core/spin_config.h"
#include "classical_spin/core/spin_model_file.h"

#include "classical_spin_build_info.h"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

namespace {

namespace sm = classical_spin::spin_model;

/// A JSON string literal, ASCII only: non-ASCII characters become \u escapes
/// (invalid UTF-8 becomes U+FFFD), so the document reads the same in any locale.
std::string json_string(const std::string& s) {
    std::string out = "\"";
    auto hex4 = [&](unsigned u) {
        char buf[8];
        std::snprintf(buf, sizeof buf, "\\u%04x", u & 0xFFFFu);
        out += buf;
    };
    for (size_t i = 0; i < s.size();) {
        const unsigned char ch = static_cast<unsigned char>(s[i]);
        if (ch < 0x80) {
            switch (ch) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (ch < 0x20) hex4(ch);
                    else out += static_cast<char>(ch);
            }
            ++i;
            continue;
        }
        // Decode one UTF-8 sequence.
        size_t n = 0;
        unsigned cp = 0;
        if ((ch & 0xE0) == 0xC0) n = 1, cp = ch & 0x1Fu;
        else if ((ch & 0xF0) == 0xE0) n = 2, cp = ch & 0x0Fu;
        else if ((ch & 0xF8) == 0xF0) n = 3, cp = ch & 0x07u;
        bool ok = n > 0 && i + n < s.size();   // the n continuation bytes are there
        for (size_t k = 1; ok && k <= n; ++k) {
            const unsigned char c = static_cast<unsigned char>(s[i + k]);
            if ((c & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (c & 0x3Fu);
        }
        static const unsigned kMin[4] = {0, 0x80, 0x800, 0x10000};
        if (ok && (cp < kMin[n] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))) ok = false;
        if (!ok) {
            hex4(0xFFFD);
            ++i;
            continue;
        }
        if (cp >= 0x10000) {
            cp -= 0x10000;
            hex4(0xD800 + (cp >> 10));
            hex4(0xDC00 + (cp & 0x3FF));
        } else {
            hex4(cp);
        }
        i += n + 1;
    }
    return out + "\"";
}

std::string json_string_or_null(const std::string& s) { return s.empty() ? "null" : json_string(s); }

/// The message without the leading "<path>: " (the planner knows the file).
std::string without_source(const std::string& msg, const std::string& path) {
    const std::string prefix = path + ": ";
    return msg.compare(0, prefix.size(), prefix) == 0 ? msg.substr(prefix.size()) : msg;
}

struct Task {
    const char* name;
    SimulationType mode;     // the engine that runs it (when engine is set)
    std::string engine;      // the simulation_mode that runs it; empty: no engine in this code
    bool can = false;
    std::vector<std::string> reasons;
};

int usage(const char* argv0, const std::string& why) {
    std::cerr << "spin_solver --support: " << why << "\nUsage: " << argv0
              << " --support MODEL.json [--model-spin-length S|quantum]\n"
                 "  prints one support/1 JSON document: which tasks spin_solver can run for the spin_model/1 file\n";
    return 2;
}

}  // namespace

int support_main(int argc, char** argv) {
    std::string path;
    std::string length = "S";
    for (int a = 2; a < argc; ++a) {
        const std::string arg = argv[a];
        const std::string key = "--model-spin-length";
        if (arg == key) {
            if (a + 1 >= argc) return usage(argv[0], key + " needs a value (S or quantum)");
            length = argv[++a];
        } else if (arg.compare(0, key.size() + 1, key + "=") == 0) {
            length = arg.substr(key.size() + 1);
        } else if (path.empty() && !(arg.size() > 1 && arg[0] == '-')) {
            path = arg;
        } else {
            return usage(argv[0], "unexpected argument '" + arg + "'");
        }
    }
    if (path.empty()) return usage(argv[0], "no model file given");
    sm::LengthConvention convention = sm::LengthConvention::S;
    try {
        convention = sm::parse_length_convention(length);
    } catch (const std::exception& e) {
        return usage(argv[0], e.what());
    }
    {
        std::error_code ec;
        std::ifstream probe(path, std::ios::binary);
        if (!std::filesystem::is_regular_file(path, ec) || !probe) {
            std::cerr << "spin_solver --support: cannot read '" << path << "'" << std::endl;
            return 2;
        }
    }

    // The run's own path: the file, its hash, its classical limit.
    std::string hash;
    std::vector<std::string> file_reasons;
    bool uniform_length = true;
    try {
        const sm::Model model = sm::read_model_file(path);
        hash = sm::model_hash(model);
        const sm::ClassicalModel cm = sm::classical_limit(model, convention);
        uniform_length = cm.uniform_length;
    } catch (const sm::ModelFileError& e) {
        file_reasons = e.reasons().empty() ? std::vector<std::string>{without_source(e.what(), path)} : e.reasons();
    } catch (const std::exception& e) {
        file_reasons = {without_source(e.what(), path)};
    }

    std::vector<Task> tasks = {
        {"ground_state", SimulationType::SIMULATED_ANNEALING, "simulated_annealing"},
        {"spectrum", SimulationType::CUSTOM, ""},
        {"thermodynamics", SimulationType::PARALLEL_TEMPERING, "parallel_tempering"},
        {"dynamics", SimulationType::MOLECULAR_DYNAMICS, "molecular_dynamics"},
        {"quench", SimulationType::CUSTOM, ""},
        {"classical_order", SimulationType::PARALLEL_TEMPERING, "parallel_tempering"},
    };
    for (Task& t : tasks) {
        if (t.engine.empty()) {
            t.reasons = {std::string(t.name) == "spectrum"
                             ? "spin_solver has no quantum energy levels: it treats every spin as a classical vector"
                             : "spin_solver has no quantum time evolution: its dynamics is classical Landau-Lifshitz "
                               "precession of spin vectors"};
            continue;
        }
        if (!file_reasons.empty()) {
            t.reasons = file_reasons;
            continue;
        }
        const std::string why = spin_model_mode_refusal(uniform_length, t.mode, t.engine);
        if (!why.empty()) t.reasons = {why};
        else t.can = true;
    }

    const std::string approximation =
        convention == sm::LengthConvention::S
            ? "classical limit (spins as vectors of length S)"
            : "classical limit (spins as vectors of length \xE2\x88\x9A(S(S+1)))";   // U+221A
    std::string version = CLASSICAL_SPIN_GIT_DESCRIBE;
    if (version == "unknown") version.clear();
    if (version.size() > 1 && version[0] == 'v' && version[1] >= '0' && version[1] <= '9') version.erase(0, 1);
    std::string commit = CLASSICAL_SPIN_GIT_COMMIT;
    if (commit == "unknown") commit.clear();

    std::string out = "{\"schema\": \"support/1\", \"code\": \"Classical_MCMC_Spin\", \"version\": " +
                      json_string_or_null(version) + ", \"commit\": " + json_string_or_null(commit) +
                      ",\n \"model_hash\": " + json_string_or_null(hash) +
                      ", \"spin_model_version\": " + json_string(sm::kSpinModelVersion) + ",\n \"tasks\": {";
    for (size_t k = 0; k < tasks.size(); ++k) {
        const Task& t = tasks[k];
        out += std::string(k ? "," : "") + "\n  " + json_string(t.name) + ": {\"can\": " + (t.can ? "true" : "false") +
               ", \"engine\": " + json_string_or_null(t.engine) + ", \"cost\": null, \"reasons\": [";
        for (size_t r = 0; r < t.reasons.size(); ++r) out += (r ? ", " : "") + json_string(t.reasons[r]);
        out += "]";
        if (t.can) out += ", \"approximation\": " + json_string(approximation);
        out += "}";
    }
    out += "}}\n";
    std::cout << out << std::flush;
    return std::cout ? 0 : 2;
}
