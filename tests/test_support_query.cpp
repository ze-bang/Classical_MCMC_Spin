/**
 * test_support_query.cpp — `spin_solver --support MODEL.json` end to end
 * (docs/SPIN_MODEL.md, "Asking before running"; ctest support_query).
 *
 * For every spin_model example in tests/data/spin_model/examples and for
 * crafted refusals (tests/data/spin_model/refusals, a lattice-form file):
 *   - `--support` exits 0 and prints one support/1 document: the fixed keys,
 *     all six tasks, "can" with no reasons and an approximation, "cannot" with
 *     at least one reason; the model hash equals spin_model's (reference.json);
 *   - the expected answer: every task but spectrum and quench for a model the
 *     engine takes, Monte Carlo only for mixed S, nothing for a refused file;
 *   - every engine named in the answer is then run for real on the file:
 *     a "can" engine completes a short run, a "cannot" engine fails and its
 *     log contains every one of the answer's reasons verbatim.
 * Also: --model-spin-length quantum, and exit status 2 with nothing on
 * stdout for a file that cannot be read.
 *
 * Usage: test_support_query <path/to/spin_solver> <mpiexec>
 */

#include "classical_spin/io/json_lite.h"

#include <sys/wait.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifndef CLASSICAL_SPIN_SOURCE_DIR
#error "CLASSICAL_SPIN_SOURCE_DIR must be defined (CMakeLists.txt)"
#endif

namespace fs = std::filesystem;
using json_lite::Value;

namespace {

int failures = 0;
std::string g_solver, g_mpiexec;
fs::path g_work;
const std::string kData = std::string(CLASSICAL_SPIN_SOURCE_DIR) + "/tests/data/spin_model/";

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "[ OK ] " : "[FAIL] ") << what << std::endl;
    if (!ok) ++failures;
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) out += (c == '\'') ? std::string("'\\''") : std::string(1, c);
    return out + "'";
}

/// Exit status of a shell command (128 + signal if it was killed).
int run(const std::string& cmd) {
    const int st = std::system(cmd.c_str());
    if (st == -1) return -1;
    if (WIFEXITED(st)) return WEXITSTATUS(st);
    if (WIFSIGNALED(st)) return 128 + WTERMSIG(st);
    return -1;
}

bool is_hex(const std::string& s, size_t min_len, size_t max_len) {
    if (s.size() < min_len || s.size() > max_len) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

const std::vector<std::string> kTasks = {"ground_state", "spectrum",  "thermodynamics",
                                         "dynamics",     "quench",    "classical_order"};
const std::set<std::string> kEngines = {"simulated_annealing", "parallel_tempering", "molecular_dynamics"};
const std::string kApproxS = "classical limit (spins as vectors of length S)";
const std::string kApproxQ = "classical limit (spins as vectors of length \xE2\x88\x9A(S(S+1)))";

/// The support/1 shape; returns "" or what is wrong.
std::string schema_problem(const Value& doc, const std::string& approximation) {
    if (!doc.is_object()) return "not a JSON object";
    const std::set<std::string> top = {"schema", "code", "version", "commit", "model_hash", "spin_model_version", "tasks"};
    std::set<std::string> seen;
    for (const auto& [k, v] : doc.members) {
        (void)v;
        if (!top.count(k)) return "unexpected key " + k;
        if (!seen.insert(k).second) return "repeated key " + k;
    }
    if (seen.size() != top.size()) return "missing keys";
    const Value& schema = *doc.find("schema");
    if (!schema.is_string() || schema.text != "support/1") return "schema is not \"support/1\"";
    const Value& code = *doc.find("code");
    if (!code.is_string() || code.text != "Classical_MCMC_Spin") return "code is not \"Classical_MCMC_Spin\"";
    const Value& version = *doc.find("version");
    if (!(version.is_null() || (version.is_string() && !version.text.empty()))) return "version";
    const Value& commit = *doc.find("commit");
    if (!(commit.is_null() || (commit.is_string() && is_hex(commit.text, 7, 40)))) return "commit is not a hash or null";
    const Value& hash = *doc.find("model_hash");
    if (!(hash.is_null() || (hash.is_string() && is_hex(hash.text, 64, 64)))) return "model_hash is not a SHA-256 or null";
    const Value& smv = *doc.find("spin_model_version");
    if (!smv.is_string() || smv.text.empty()) return "spin_model_version";
    const Value& tasks = *doc.find("tasks");
    if (!tasks.is_object() || tasks.members.size() != kTasks.size()) return "tasks does not hold the six tasks";
    for (const std::string& name : kTasks) {
        const Value* t = tasks.find(name);
        if (!t || !t->is_object()) return "task " + name + " missing";
        const std::set<std::string> allowed = {"can", "engine", "cost", "reasons", "approximation"};
        for (const auto& [k, v] : t->members) {
            (void)v;
            if (!allowed.count(k)) return name + ": unexpected key " + k;
        }
        const Value* can = t->find("can");
        const Value* engine = t->find("engine");
        const Value* cost = t->find("cost");
        const Value* reasons = t->find("reasons");
        const Value* approx = t->find("approximation");
        if (!can || !can->is_bool()) return name + ": can is not true/false";
        if (!engine || !(engine->is_null() || (engine->is_string() && kEngines.count(engine->text))))
            return name + ": engine is not null or a simulation mode";
        if (!cost) return name + ": no cost";
        if (cost->is_object()) {
            const Value* ch = cost->find("core_hours");
            const Value* mem = cost->find("memory_gb");
            if (!ch || !ch->is_number() || !mem || !mem->is_number()) return name + ": cost lacks core_hours/memory_gb";
        } else if (!cost->is_null()) {
            return name + ": cost is not null or an object";
        }
        if (!reasons || !reasons->is_array()) return name + ": reasons is not a list";
        for (const Value& r : reasons->items)
            if (!r.is_string() || r.text.empty()) return name + ": a reason is not a sentence";
        if (can->boolean) {
            if (!reasons->items.empty()) return name + ": can, yet reasons are given";
            if (engine->is_null()) return name + ": can, but no engine";
            if (!approx || !approx->is_string() || approx->text != approximation)
                return name + ": approximation is not \"" + approximation + "\"";
        } else {
            if (reasons->items.empty()) return name + ": cannot, without a reason";
            if (approx) return name + ": cannot, yet an approximation is given";
        }
        if ((name == "spectrum" || name == "quench") && (can->boolean || !engine->is_null()))
            return name + ": a classical code cannot do it";
    }
    return "";
}

struct Answer {
    int status = -1;
    std::string out, err;
    Value doc;
    bool parsed = false;
};

Answer support(const std::string& model, const std::string& tag, const std::string& extra = "") {
    Answer a;
    const fs::path out = g_work / (tag + ".support.json"), err = g_work / (tag + ".support.err");
    a.status = run(quote(g_solver) + " --support " + quote(model) + extra + " > " + quote(out.string()) + " 2> " +
                   quote(err.string()));
    a.out = read_file(out);
    a.err = read_file(err);
    try {
        a.doc = json_lite::parse(a.out);
        a.parsed = true;
    } catch (const std::exception& e) {
        a.err += std::string("\n(parse error: ") + e.what() + ")";
    }
    return a;
}

/// A short real run of `engine` on `model`; returns the exit status, the log in `log`.
int short_run(const std::string& model, const std::string& engine, const std::string& tag, std::string& log) {
    const fs::path dir = g_work / (tag + "." + engine);
    fs::create_directories(dir);
    std::string cfg = "system = spin_model\nmodel_file = " + model + "\nseed = 7\noutput_dir = out\n";
    cfg += "simulation_mode = " + engine + "\n";
    if (engine == "simulated_annealing") {
        cfg += "T_start = 1.0\nT_end = 0.05\ncooling_rate = 0.7\nannealing_steps = 20\n";
    } else if (engine == "parallel_tempering") {
        cfg += "T_start = 1.0\nT_end = 0.1\nannealing_steps = 100\npt_exchange_frequency = 5\nprobe_rate = 10\n"
               "pt_optimize_temperatures = false\nranks_to_write = 0\n";
    } else {   // molecular_dynamics
        cfg += "T_start = 1.0\nT_end = 0.1\ncooling_rate = 0.7\nannealing_steps = 10\nmd_time_start = 0.0\n"
               "md_time_end = 1.0\nmd_timestep = 0.05\nmd_save_interval = 4\nmd_integrator = spherical_midpoint\n";
    }
    std::ofstream(dir / "run.param") << cfg;
    const std::string launcher =
        engine == "parallel_tempering"
            ? quote(g_mpiexec) + " --oversubscribe --allow-run-as-root -np 2 " + quote(g_solver)
            : quote(g_solver);
    const int status = run("cd " + quote(dir.string()) + " && timeout 300 " + launcher + " run.param > log.txt 2>&1");
    log = read_file(dir / "log.txt");
    return status;
}

std::string tail(const std::string& s, size_t n = 1200) { return s.size() > n ? "..." + s.substr(s.size() - n) : s; }

/// Check one file: schema, the expected set of "can" tasks, the model hash, and
/// a real run of every engine the answer names.
void check_file(const std::string& model, const std::string& tag, const std::set<std::string>& expect_can,
                const std::string& expect_hash, bool expect_hash_null) {
    const Answer a = support(model, tag);
    check(a.status == 0, tag + ": --support exits 0 (got " + std::to_string(a.status) + ")" +
                             (a.status ? "\n" + tail(a.err) : ""));
    if (!a.parsed) {
        check(false, tag + ": --support prints one JSON document\n" + tail(a.out) + tail(a.err));
        return;
    }
    const std::string bad = schema_problem(a.doc, kApproxS);
    check(bad.empty(), tag + ": the answer is support/1" + (bad.empty() ? "" : " (" + bad + ")"));
    if (!bad.empty()) return;
    const Value& tasks = *a.doc.find("tasks");
    std::set<std::string> can;
    for (const std::string& name : kTasks)
        if (tasks.find(name)->find("can")->boolean) can.insert(name);
    std::string listed;
    for (const std::string& c : can) listed += " " + c;
    check(can == expect_can, tag + ": can do exactly the expected tasks (got:" + listed + ")");
    const Value& hash = *a.doc.find("model_hash");
    if (expect_hash_null) check(hash.is_null(), tag + ": no model hash for a file refused before its terms are read");
    else if (!expect_hash.empty()) check(hash.is_string() && hash.text == expect_hash, tag + ": model hash equals spin_model's");
    else check(hash.is_string(), tag + ": model hash given");

    // Every engine the answer names: one real run.
    std::map<std::string, std::vector<std::string>> by_engine;   // engine -> tasks
    for (const std::string& name : kTasks) {
        const Value* e = tasks.find(name)->find("engine");
        if (e->is_string()) by_engine[e->text].push_back(name);
    }
    for (const auto& [engine, names] : by_engine) {
        // Tasks run by one engine get one answer.
        bool same = true;
        for (const std::string& n : names)
            same = same && tasks.find(n)->find("can")->boolean == tasks.find(names[0])->find("can")->boolean &&
                   tasks.find(n)->find("reasons")->items.size() == tasks.find(names[0])->find("reasons")->items.size();
        check(same, tag + ": tasks run by " + engine + " get the same answer");
        const Value& t = *tasks.find(names[0]);
        std::string log;
        const int status = short_run(model, engine, tag, log);
        if (t.find("can")->boolean) {
            check(status == 0 && log.find("completed successfully") != std::string::npos,
                  tag + ": \"can\" " + names[0] + ": a short " + engine + " run completes" +
                      (status == 0 ? "" : " (exit " + std::to_string(status) + ")\n" + tail(log)));
        } else {
            check(status != 0 && status != 124, tag + ": \"cannot\" " + names[0] + ": the " + engine +
                                                    " run is refused (exit " + std::to_string(status) + ")");
            for (const Value& r : t.find("reasons")->items)
                check(log.find(r.text) != std::string::npos,
                      tag + ": the run's refusal states the reason \"" + r.text.substr(0, 90) + "...\"" +
                          (log.find(r.text) != std::string::npos ? "" : "\n" + tail(log)));
        }
    }
}

std::string reason_of(const Answer& a, const std::string& task) {
    if (!a.parsed || !a.doc.find("tasks")) return "";
    const Value* t = a.doc.find("tasks")->find(task);
    if (!t || !t->find("reasons") || t->find("reasons")->items.empty()) return "";
    return t->find("reasons")->items[0].text;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || std::string(argv[2]).empty()) {
        std::cerr << "usage: test_support_query <spin_solver> <mpiexec>" << std::endl;
        return 2;
    }
    g_solver = fs::absolute(argv[1]).string();
    g_mpiexec = argv[2];
    char tmpl[] = "/tmp/support_query_XXXXXX";
    const char* w = mkdtemp(tmpl);
    if (!w) {
        std::cerr << "mkdtemp failed" << std::endl;
        return 2;
    }
    g_work = w;

    // Model hashes from the reference reader.
    std::map<std::string, std::string> ref_hash;
    std::string ref_version;
    {
        const Value ref = json_lite::parse(read_file(kData + "reference.json"));
        ref_version = ref.find("spin_model_version")->text;
        for (const Value& m : ref.find("models")->items) ref_hash[m.find("file")->text] = m.find("model_hash")->text;
    }

    const std::set<std::string> all = {"classical_order", "dynamics", "ground_state", "thermodynamics"};
    const std::set<std::string> mc_only = {"classical_order", "ground_state", "thermodynamics"};
    const std::set<std::string> none;

    // 1. The 13 spin_model examples.
    size_t n_examples = 0;
    std::vector<fs::path> examples;
    for (const auto& e : fs::directory_iterator(kData + "examples"))
        if (e.path().extension() == ".json") examples.push_back(e.path());
    std::sort(examples.begin(), examples.end());
    for (const fs::path& p : examples) {
        const std::string stem = p.stem().string();
        const std::set<std::string> expect =
            stem == "square_ring_exchange" ? none : stem == "mixed_spin_chain" ? mc_only : all;
        check_file(p.string(), stem, expect, ref_hash["examples/" + p.filename().string()], false);
        ++n_examples;
    }
    check(n_examples == 13, "all 13 spin_model examples checked (found " + std::to_string(n_examples) + ")");

    // 2. Crafted refusals: every classical task refused, with the run's reason.
    const std::vector<std::pair<std::string, std::string>> refusals = {
        {"four_spin_product", "a product of 4 spins"},
        {"three_factors_one_site", "3 factors on one site"},
        {"infinite_chain", "infinite model"},
        {"repeated_site", "a site appears more than once"},
        {"non_hermitian", "H is not Hermitian"},
    };
    for (const auto& [stem, phrase] : refusals) {
        const std::string path = kData + "refusals/" + stem + ".json";
        check_file(path, stem, none, "", stem == "infinite_chain");
        const Answer a = support(path, stem + ".phrase");
        check(reason_of(a, "ground_state").find(phrase) != std::string::npos,
              stem + ": the reason names the obstacle (\"" + phrase + "\")");
    }
    // A lattice-form file: refused with the command that expands it.
    check_file(kData + "lattice/square_heisenberg_L6.json", "lattice_form", none, "", true);
    {
        const Answer a = support(kData + "lattice/square_heisenberg_L6.json", "lattice_form.phrase");
        check(reason_of(a, "thermodynamics").find("this is the lattice form") != std::string::npos,
              "lattice_form: the reason says how to expand the file");
    }

    // 3. The mixed-S restriction names the spin lengths.
    {
        const Answer a = support(kData + "examples/mixed_spin_chain.json", "mixed.phrase");
        check(reason_of(a, "dynamics").find("different spin lengths") != std::string::npos,
              "mixed_spin_chain: dynamics is refused because the spin lengths differ");
    }

    // 4. --model-spin-length quantum: the same answer, the quantum length named.
    for (const std::string stem : {"xxz_chain", "mixed_spin_chain"}) {
        const std::string path = kData + "examples/" + stem + ".json";
        const Answer s = support(path, stem + ".S");
        const Answer q = support(path, stem + ".quantum", " --model-spin-length quantum");
        const Answer q2 = support(path, stem + ".quantum2", " --model-spin-length=quantum");
        check(q.status == 0 && q.parsed && schema_problem(q.doc, kApproxQ).empty(),
              stem + ": --model-spin-length quantum gives support/1 with the length sqrt(S(S+1))" +
                  (q.parsed ? " " + schema_problem(q.doc, kApproxQ) : ""));
        check(q2.status == 0 && q2.out == q.out, stem + ": --model-spin-length=quantum is the same option");
        bool same = s.parsed && q.parsed;
        for (const std::string& name : kTasks)
            same = same && s.doc.find("tasks")->find(name)->find("can")->boolean ==
                               q.doc.find("tasks")->find(name)->find("can")->boolean;
        same = same && s.doc.find("model_hash")->text == q.doc.find("model_hash")->text;
        check(same, stem + ": the length convention changes neither the tasks nor the model hash");
    }

    // 5. Fixed fields.
    {
        const Answer a = support(kData + "examples/xxz_chain.json", "fields");
        check(a.parsed && a.doc.find("spin_model_version")->text == ref_version,
              "spin_model_version is the reference reader's release the test data come from (" + ref_version + ")");
        const Value* c = a.parsed ? a.doc.find("commit") : nullptr;
        std::cout << "       version " << (a.parsed && a.doc.find("version")->is_string() ? a.doc.find("version")->text : "null")
                  << ", commit " << (c && c->is_string() ? c->text : "null") << std::endl;
    }

    // 6. A file that cannot be read: exit status 2, nothing on stdout.
    {
        const Answer a = support((g_work / "no_such_model.json").string(), "missing");
        check(a.status == 2 && a.out.empty(), "an unreadable file: exit 2 and no document (got " +
                                                  std::to_string(a.status) + ")");
        const Answer d = support(g_work.string(), "directory");
        check(d.status == 2 && d.out.empty(), "a directory: exit 2 and no document");
        const Answer u = support(kData + "examples/xxz_chain.json", "badopt", " --model-spin-length 2");
        check(u.status == 2 && u.out.empty(), "a bad --model-spin-length: exit 2 and no document");
    }

    std::error_code ec;
    if (failures == 0) fs::remove_all(g_work, ec);
    else std::cout << "work files kept in " << g_work.string() << std::endl;
    std::cout << (failures ? "test_support_query: " + std::to_string(failures) + " check(s) FAILED"
                           : "test_support_query: all checks passed")
              << std::endl;
    return failures ? 1 : 0;
}
