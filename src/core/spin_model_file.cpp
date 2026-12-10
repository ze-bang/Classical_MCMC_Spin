/**
 * spin_model_file.cpp — reader of `spin_model/1` model files (explicit form),
 * their canonical form and model hash, and their classical limit as a
 * spin_solver unit cell. See include/classical_spin/core/spin_model_file.h
 * and docs/SPIN_MODEL.md.
 *
 * The parsing rules follow spin_model's reference reader (core.py:
 * model_from_explicit, term_products, canonical): the same keys, the same
 * shortcut expansion and the same refusals, so a file means the same
 * Hamiltonian here as in every other code that reads it.
 */

#include "classical_spin/core/spin_model_file.h"

#include "classical_spin/io/json_lite.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>

namespace classical_spin {
namespace spin_model {

namespace {

using json_lite::Value;
using cplx = std::complex<double>;

constexpr int kMaxTwoS = 40;          // S <= 20, as spin_model
constexpr double kCanonicalTol = 1e-14;
constexpr Op kAxes[3] = {Op::Sx, Op::Sy, Op::Sz};

[[noreturn]] void fail(const std::string& source, const std::string& where, const std::string& why) {
    throw ModelFileError(source + ": " + (where.empty() ? "" : where + ": ") + why);
}

std::string fmt(double x) {
    std::ostringstream os;
    os << std::setprecision(17) << x;
    return os.str();
}

// ---- small JSON helpers ---------------------------------------------------------------------------------------
double real_number(const Value& v, const std::string& src, const std::string& where) {
    if (!v.is_number()) fail(src, where, std::string("expected a number, got ") + v.kind_name());
    double x = 0.0;
    try {
        x = v.number();
    } catch (const std::exception& e) {
        fail(src, where, e.what());
    }
    if (!std::isfinite(x)) fail(src, where, "values must be finite");
    return x;
}

/// A coefficient: a real number or [re, im].
cplx coefficient(const Value& v, const std::string& src, const std::string& where) {
    if (v.is_array()) {
        if (v.items.size() != 2) fail(src, where, "a complex coefficient is [re, im]");
        return {real_number(v.items[0], src, where), real_number(v.items[1], src, where)};
    }
    if (!v.is_number()) fail(src, where, std::string("coefficient is not a number or [re, im] (got ") +
                                             v.kind_name() + ")");
    return {real_number(v, src, where), 0.0};
}

size_t site_index(const Value& v, const std::string& src, const std::string& where) {
    if (!v.is_integer_literal()) fail(src, where, "a site index is a non-negative integer (written without '.')");
    if (v.text[0] == '-') fail(src, where, "site index " + v.text + " is negative");
    if (v.text.size() > 18) fail(src, where, "site index " + v.text + " is too large");
    return static_cast<size_t>(std::stoull(v.text));
}

std::vector<double> real_list(const Value& v, const std::string& src, const std::string& where) {
    if (!v.is_array()) fail(src, where, std::string("expected a list of numbers, got ") + v.kind_name());
    std::vector<double> out;
    for (size_t k = 0; k < v.items.size(); ++k)
        out.push_back(real_number(v.items[k], src, where + "[" + std::to_string(k) + "]"));
    return out;
}

Eigen::Vector3d vec3(const Value& v, const std::string& src, const std::string& where) {
    const std::vector<double> x = real_list(v, src, where);
    if (x.size() != 3) fail(src, where, "expected 3 numbers, got " + std::to_string(x.size()));
    return Eigen::Vector3d(x[0], x[1], x[2]);
}

Eigen::Matrix3d mat3(const Value& v, const std::string& src, const std::string& where) {
    if (!v.is_array() || v.items.size() != 3) fail(src, where, "expected a 3 x 3 matrix (3 rows of 3 numbers)");
    Eigen::Matrix3d m;
    for (int r = 0; r < 3; ++r) m.row(r) = vec3(v.items[r], src, where + "[" + std::to_string(r) + "]").transpose();
    return m;
}

/// A 3 x 3 coupling from a number (times the identity, or times zz for
/// scalar_zz), 3 numbers (the diagonal) or a 3 x 3 matrix.
Eigen::Matrix3d coupling3(const Value& v, const std::string& src, const std::string& where, bool scalar_zz) {
    if (v.is_number()) {
        const double x = real_number(v, src, where);
        Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
        if (scalar_zz) m(2, 2) = x;
        else m = x * Eigen::Matrix3d::Identity();
        return m;
    }
    if (v.is_array() && v.items.size() == 3 && v.items[0].is_number()) {
        Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
        m.diagonal() = vec3(v, src, where);
        return m;
    }
    if (v.is_array() && v.items.size() == 3) return mat3(v, src, where);
    fail(src, where, "expected a number, 3 numbers or a 3 x 3 matrix");
}

/// 2S from 0.5, 1, 1.5, ... or a string "1/2", "3/2", "1".
int two_s(const Value& v, const std::string& src, const std::string& where) {
    double val = 0.0;
    if (v.is_number()) {
        val = real_number(v, src, where);
    } else if (v.is_string()) {
        std::string s = v.text;
        s.erase(0, s.find_first_not_of(" \t"));
        s.erase(s.find_last_not_of(" \t") + 1);
        const size_t slash = s.find('/');
        try {
            size_t used = 0;
            if (slash == std::string::npos) {
                val = std::stod(s, &used);
                if (used != s.size()) throw std::invalid_argument("trailing text");
            } else {
                const std::string a = s.substr(0, slash), b = s.substr(slash + 1);
                size_t ua = 0, ub = 0;
                const long na = std::stol(a, &ua), nb = std::stol(b, &ub);
                if (ua != a.size() || ub != b.size() || nb == 0) throw std::invalid_argument("bad fraction");
                val = double(na) / double(nb);
            }
        } catch (const std::exception&) {
            fail(src, where, "S = \"" + v.text + "\" is not a number");
        }
    } else {
        fail(src, where, std::string("S must be a number or a string such as \"3/2\", got ") + v.kind_name());
    }
    const double t = std::round(2.0 * val);
    if (!(t >= 1 && t <= kMaxTwoS) || std::abs(2.0 * val - t) > 1e-12)
        fail(src, where, "S = " + fmt(val) + " is not a half-integer between 1/2 and " + std::to_string(kMaxTwoS / 2));
    return static_cast<int>(t);
}

/// A frame: a 3 x 3 rotation (rows: local x, y, z in global axes) or
/// {"z": [...], "x": [...]} (normalised; x perpendicular to z; y = z x x).
Eigen::Matrix3d frame(const Value& v, const std::string& src, const std::string& where) {
    Eigen::Matrix3d R;
    if (v.is_object()) {
        if (v.members.size() != 2 || !v.find("z") || !v.find("x"))
            fail(src, where, "a frame object has exactly the keys \"z\" and \"x\"");
        Eigen::Vector3d z = vec3(*v.find("z"), src, where + ".z");
        Eigen::Vector3d x = vec3(*v.find("x"), src, where + ".x");
        if (z.norm() < 1e-12 || x.norm() < 1e-12) fail(src, where, "zero axis");
        z /= z.norm();
        x /= x.norm();
        if (std::abs(z.dot(x)) > 1e-9) fail(src, where, "x is not perpendicular to z (x.z = " + fmt(z.dot(x)) + ")");
        R.row(0) = x.transpose();
        R.row(1) = z.cross(x).transpose();
        R.row(2) = z.transpose();
    } else {
        R = mat3(v, src, where);
    }
    if ((R * R.transpose() - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-9 ||
        std::abs(R.determinant() - 1.0) > 1e-9)
        fail(src, where, "rows must be an orthonormal right-handed frame (local x, y, z)");
    return R;
}

Op parse_op(const Value& v, const std::string& src, const std::string& where) {
    if (v.is_string()) {
        if (v.text == "Sx") return Op::Sx;
        if (v.text == "Sy") return Op::Sy;
        if (v.text == "Sz") return Op::Sz;
        if (v.text == "Sp") return Op::Sp;
        if (v.text == "Sm") return Op::Sm;
        if (v.text == "Id") return Op::Id;
    }
    fail(src, where, "unknown operator " + (v.is_string() ? "\"" + v.text + "\"" : std::string(v.kind_name())) +
                         "; allowed Sx, Sy, Sz, Sp, Sm, Id");
}

const std::set<std::string>& term_keys() {
    static const std::set<std::string> k = {"ops", "exchange", "field", "single_ion", "chirality", "c",
                                            "hc", "sites", "frame", "on", "basis", "comment"};
    return k;
}

/// One explicit-form term -> products (spin_model core.term_products, explicit = True).
void expand_term(const Value& t, size_t k, const Model& m, std::vector<Product>& out, bool& used_global_frame) {
    const std::string& src = m.source;
    const std::string where = "terms[" + std::to_string(k) + "]";
    if (!t.is_object()) fail(src, where, "a term is a JSON object");
    for (const auto& [key, val] : t.members) {
        (void)val;
        if (!term_keys().count(key))
            fail(src, where, "unknown key \"" + key +
                                 "\" (allowed: c, chirality, comment, exchange, field, frame, hc, ops, single_ion, sites)");
    }
    if (t.find("on")) fail(src, where, "\"on\" belongs to the lattice form");
    if (t.find("basis")) fail(src, where, "\"basis\" belongs to the lattice form");
    static const char* kinds[] = {"ops", "exchange", "field", "single_ion", "chirality"};
    std::string kind;
    int n_kinds = 0;
    for (const char* kd : kinds)
        if (t.find(kd)) {
            kind = kd;
            ++n_kinds;
        }
    if (n_kinds != 1)
        fail(src, where, "a term has exactly one of ops, exchange, field, single_ion, chirality (found " +
                             std::to_string(n_kinds) + ")");
    std::string fr = "local";
    if (const Value* f = t.find("frame")) {
        if (!f->is_string() || (f->text != "local" && f->text != "global"))
            fail(src, where, "frame must be \"local\" or \"global\"");
        fr = f->text;
    }
    if (kind != "ops" && t.find("c")) fail(src, where, "\"c\" belongs to ops terms; a shortcut carries its own couplings");
    if (kind != "ops" && t.find("hc")) fail(src, where, "\"hc\" belongs to ops terms");
    if (kind == "ops" && fr == "global")
        fail(src, where, "ops terms act in the sites' own frames; \"frame\": \"global\" is for shortcuts");

    if (kind == "ops") {
        if (t.find("sites")) fail(src, where, "an explicit ops term names its sites inside \"ops\"");
        const cplx c = t.find("c") ? coefficient(*t.find("c"), src, where + ".c") : cplx(1.0, 0.0);
        const Value& ops = *t.find("ops");
        if (!ops.is_array() || ops.items.empty()) fail(src, where, "\"ops\" is a non-empty list of [op, index]");
        Product p;
        p.c = c;
        p.term_index = k;
        for (size_t j = 0; j < ops.items.size(); ++j) {
            const Value& f = ops.items[j];
            const std::string w = where + ".ops[" + std::to_string(j) + "]";
            if (!f.is_array() || f.items.size() != 2) fail(src, w, "a factor is [op, index]");
            const Op op = parse_op(f.items[0], src, w);
            const size_t s = site_index(f.items[1], src, w);
            if (s >= m.N) fail(src, w, "site " + std::to_string(s) + " out of range for N = " + std::to_string(m.N));
            p.ops.push_back({op, s});
        }
        out.push_back(p);
        if (const Value* hc = t.find("hc")) {
            if (!hc->is_bool()) fail(src, where, "\"hc\" is true or false");
            if (hc->boolean) {
                Product a;
                a.c = std::conj(c);
                a.term_index = k;
                for (auto it = p.ops.rbegin(); it != p.ops.rend(); ++it) {
                    Op o = it->op;
                    if (o == Op::Sp) o = Op::Sm;
                    else if (o == Op::Sm) o = Op::Sp;
                    a.ops.push_back({o, it->site});
                }
                out.push_back(a);
            }
        }
        return;
    }

    // Shortcuts: explicit sites.
    const Value* sv = t.find("sites");
    if (!sv) fail(src, where, "an explicit " + kind + " term needs \"sites\"");
    if (!sv->is_array()) fail(src, where, "\"sites\" is a list of site indices");
    std::vector<size_t> sites;
    for (size_t j = 0; j < sv->items.size(); ++j) {
        const size_t s = site_index(sv->items[j], src, where + ".sites[" + std::to_string(j) + "]");
        if (s >= m.N) fail(src, where, "site " + std::to_string(s) + " out of range for N = " + std::to_string(m.N));
        sites.push_back(s);
    }
    auto need = [&](size_t n) {
        if (sites.size() != n)
            fail(src, where, kind + " acts on " + std::to_string(n) + " sites, got " + std::to_string(sites.size()));
        std::set<size_t> distinct(sites.begin(), sites.end());
        if (distinct.size() != n) fail(src, where, kind + " needs " + std::to_string(n) + " distinct sites");
    };
    auto R = [&](size_t j) -> Eigen::Matrix3d {
        if (m.frames.empty()) return Eigen::Matrix3d::Identity();
        return m.frames[sites[j]];
    };
    const bool global = (fr == "global");
    if (global) used_global_frame = true;
    auto push = [&](double c, std::initializer_list<Factor> f) {
        Product p;
        p.c = cplx(c, 0.0);
        p.ops.assign(f);
        p.term_index = k;
        out.push_back(p);
    };
    if (kind == "exchange") {
        need(2);
        Eigen::Matrix3d J = coupling3(*t.find("exchange"), src, where + ".exchange", false);
        if (global) J = (R(0) * J * R(1).transpose()).eval();
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                if (J(a, b) != 0.0) push(J(a, b), {{kAxes[a], sites[0]}, {kAxes[b], sites[1]}});
    } else if (kind == "field") {
        need(1);
        Eigen::Vector3d h = vec3(*t.find("field"), src, where + ".field");
        if (global) h = (R(0) * h).eval();
        for (int a = 0; a < 3; ++a)
            if (h(a) != 0.0) push(h(a), {{kAxes[a], sites[0]}});
    } else if (kind == "single_ion") {
        need(1);
        Eigen::Matrix3d D = coupling3(*t.find("single_ion"), src, where + ".single_ion", true);
        if (global) D = (R(0) * D * R(0).transpose()).eval();
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                if (D(a, b) != 0.0) push(D(a, b), {{kAxes[a], sites[0]}, {kAxes[b], sites[0]}});
    } else {   // chirality
        need(3);
        const double chi = real_number(*t.find("chirality"), src, where + ".chirality");
        double T[3][3][3] = {};
        auto eps = [](int a, int b, int c) -> double {
            if (a == b || b == c || a == c) return 0.0;
            return ((a == 0 && b == 1) || (a == 1 && b == 2) || (a == 2 && b == 0)) ? 1.0 : -1.0;
        };
        if (global) {
            const Eigen::Matrix3d R0 = R(0), R1 = R(1), R2 = R(2);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    for (int l = 0; l < 3; ++l) {
                        double s = 0.0;
                        for (int a = 0; a < 3; ++a)
                            for (int b = 0; b < 3; ++b)
                                for (int c = 0; c < 3; ++c) s += eps(a, b, c) * R0(i, a) * R1(j, b) * R2(l, c);
                        T[i][j][l] = s;
                    }
        } else {
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    for (int c = 0; c < 3; ++c) T[a][b][c] = eps(a, b, c);
        }
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                for (int c = 0; c < 3; ++c)
                    if (chi * T[a][b][c] != 0.0)
                        push(chi * T[a][b][c], {{kAxes[a], sites[0]}, {kAxes[b], sites[1]}, {kAxes[c], sites[2]}});
    }
}

/// Positions and cluster periods from geometry (optional; malformed geometry is ignored).
void read_geometry(const Value& g, Model& m) {
    if (!g.is_object()) return;
    auto padded = [](const Value& v, Eigen::Vector3d& out) -> bool {
        if (!v.is_array() || v.items.empty() || v.items.size() > 3) return false;
        out.setZero();
        for (size_t d = 0; d < v.items.size(); ++d) {
            if (!v.items[d].is_number()) return false;
            out(Eigen::Index(d)) = v.items[d].number();
        }
        return out.allFinite();
    };
    if (const Value* pos = g.find("positions"); pos && pos->is_array() && pos->items.size() == m.N) {
        std::vector<Eigen::Vector3d> p(m.N);
        bool ok = true;
        for (size_t s = 0; s < m.N && ok; ++s) ok = padded(pos->items[s], p[s]);
        if (ok) m.positions = p;
    }
    // Cluster periods: rows of the supercell matrix times the primitive
    // vectors, or L_k a_k; the remaining directions get unit vectors.
    const Value* vec = g.find("vectors");
    const Value* cl = g.find("cluster");
    if (!vec || !vec->is_array() || vec->items.empty() || vec->items.size() > 3 || !cl || !cl->is_object()) return;
    const size_t d = vec->items.size();
    std::vector<Eigen::Vector3d> a(d);
    for (size_t k = 0; k < d; ++k)
        if (!padded(vec->items[k], a[k])) return;
    std::vector<Eigen::Vector3d> P;
    const Value* sc = cl->find("supercell");
    if (sc && sc->is_array() && sc->items.size() == d) {
        for (size_t r = 0; r < d; ++r) {
            const Value& row = sc->items[r];
            if (!row.is_array() || row.items.size() != d) return;
            Eigen::Vector3d v = Eigen::Vector3d::Zero();
            for (size_t c = 0; c < d; ++c) {
                if (!row.items[c].is_number()) return;
                v += row.items[c].number() * a[c];
            }
            P.push_back(v);
        }
    } else if (const Value* L = cl->find("L"); L && L->is_array() && L->items.size() == d) {
        for (size_t k = 0; k < d; ++k) {
            if (!L->items[k].is_number()) return;
            P.push_back(L->items[k].number() * a[k]);
        }
    } else {
        return;
    }
    for (size_t k = d; k < 3; ++k) {
        Eigen::Vector3d e = Eigen::Vector3d::Zero();
        e(Eigen::Index(k)) = 1.0;
        P.push_back(e);
    }
    Eigen::Matrix3d A;
    for (int k = 0; k < 3; ++k) A.col(k) = P[size_t(k)];
    if (!A.allFinite() || !(std::abs(A.determinant()) > 1e-12)) return;
    m.cell_vectors = P;
}

// ---- Python-compatible number formatting and exact summation (for the hash) ------------------------------------

/// repr() of a Python float (the shortest round-trip digits, Python's layout).
std::string py_repr(double x) {
    if (x == 0.0) return std::signbit(x) ? "-0.0" : "0.0";
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
    std::string s(buf, r.ptr);
    const bool neg = (s[0] == '-');
    if (neg) s.erase(0, 1);
    const size_t e = s.find('e');
    const std::string mant = s.substr(0, e);
    const int exp10 = std::stoi(s.substr(e + 1));
    std::string digits;
    for (char ch : mant)
        if (ch != '.') digits += ch;
    const int decpt = exp10 + 1;   // x = 0.d1d2... * 10^decpt
    std::string out;
    if (decpt > -4 && decpt <= 16) {
        const int nd = static_cast<int>(digits.size());
        if (decpt <= 0) out = "0." + std::string(size_t(-decpt), '0') + digits;
        else if (decpt >= nd) out = digits + std::string(size_t(decpt - nd), '0') + ".0";
        else out = digits.substr(0, size_t(decpt)) + "." + digits.substr(size_t(decpt));
    } else {
        out = digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        const int ee = decpt - 1;
        std::string es = std::to_string(std::abs(ee));
        if (es.size() < 2) es = "0" + es;
        out += std::string("e") + (ee < 0 ? "-" : "+") + es;
    }
    return neg ? "-" + out : out;
}

/// Python's math.fsum: the correctly rounded sum (Shewchuk's partials).
double fsum(const std::vector<double>& xs) {
    std::vector<double> partials;
    for (double x : xs) {
        size_t i = 0;
        for (double y : partials) {
            if (std::abs(x) < std::abs(y)) std::swap(x, y);
            const double hi = x + y;
            const double lo = y - (hi - x);
            if (lo != 0.0) partials[i++] = lo;
            x = hi;
        }
        partials.resize(i);
        partials.push_back(x);
    }
    size_t n = partials.size();
    double hi = 0.0;
    if (n > 0) {
        hi = partials[--n];
        double lo = 0.0;
        while (n > 0) {
            const double x = hi;
            const double y = partials[--n];
            hi = x + y;
            const double yr = hi - x;
            lo = y - yr;
            if (lo != 0.0) break;
        }
        if (n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0))) {
            const double y = lo * 2.0;
            const double x = hi + y;
            const double yr = x - hi;
            if (y == yr) hi = x;
        }
    }
    return hi;
}

cplx fsum_c(const std::vector<cplx>& parts) {
    std::vector<double> re, im;
    for (const cplx& p : parts) {
        re.push_back(p.real());
        im.push_back(p.imag());
    }
    return {fsum(re) + 0.0, fsum(im) + 0.0};
}

/// True if a product of Sz/Sp/Sm on one site of spin twoS/2 is the zero
/// matrix. Each such product has one nonzero per row at most, so an entry is a
/// single product of factors and vanishes exactly when one factor does.
bool vanishes_on_site(int twoS, const std::vector<Op>& factors) {
    const double S = twoS / 2.0;
    for (int k0 = 0; k0 <= twoS; ++k0) {
        int k = k0;   // basis digit: m = S - k
        double amp = 1.0;
        for (auto it = factors.rbegin(); it != factors.rend() && amp != 0.0; ++it) {
            const double m = S - k;
            if (*it == Op::Sz) {
                amp *= m;
            } else if (*it == Op::Sp) {
                if (k == 0) amp = 0.0;
                else {
                    amp *= std::sqrt(S * (S + 1) - m * (m + 1));
                    --k;
                }
            } else if (*it == Op::Sm) {
                if (k == twoS) amp = 0.0;
                else {
                    amp *= std::sqrt(S * (S + 1) - m * (m - 1));
                    ++k;
                }
            }
        }
        if (amp != 0.0) return false;
    }
    return true;
}

Eigen::Vector3cd component(Op op) {
    switch (op) {
        case Op::Sx: return Eigen::Vector3cd(1.0, 0.0, 0.0);
        case Op::Sy: return Eigen::Vector3cd(0.0, 1.0, 0.0);
        case Op::Sz: return Eigen::Vector3cd(0.0, 0.0, 1.0);
        case Op::Sp: return Eigen::Vector3cd(cplx(1.0, 0.0), cplx(0.0, 1.0), cplx(0.0, 0.0));
        case Op::Sm: return Eigen::Vector3cd(cplx(1.0, 0.0), cplx(0.0, -1.0), cplx(0.0, 0.0));
        case Op::Id: break;
    }
    return Eigen::Vector3cd::Zero();
}

std::string describe_product(const Product& p) {
    std::ostringstream os;
    os << "terms[" << p.term_index << "] (";
    if (p.c.imag() == 0.0) os << fmt(p.c.real());
    else os << "[" << fmt(p.c.real()) << ", " << fmt(p.c.imag()) << "]";
    os << ")";
    for (const Factor& f : p.ops) os << " " << op_name(f.op) << "(" << f.site << ")";
    return os.str();
}

}  // namespace

// ================================================================================================================

LengthConvention parse_length_convention(const std::string& text) {
    if (text == "S" || text == "s") return LengthConvention::S;
    if (text == "quantum" || text == "Quantum" || text == "sqrt(S(S+1))") return LengthConvention::Quantum;
    throw ModelFileError("model_spin_length = '" + text + "': use S (|S_i| = S, the default) or quantum "
                         "(|S_i| = sqrt(S(S+1)))");
}

std::string length_convention_name(LengthConvention c) {
    return c == LengthConvention::S ? "S" : "quantum";
}

const char* op_name(Op op) {
    switch (op) {
        case Op::Sx: return "Sx";
        case Op::Sy: return "Sy";
        case Op::Sz: return "Sz";
        case Op::Sp: return "Sp";
        case Op::Sm: return "Sm";
        case Op::Id: return "Id";
    }
    return "?";
}

bool Model::uniform_S() const {
    return std::all_of(twoS.begin(), twoS.end(), [&](int t) { return t == twoS.front(); });
}

Model parse_model(const std::string& json_text, const std::string& source) {
    Model m;
    m.source = source;
    Value doc;
    try {
        doc = json_lite::parse(json_text);
    } catch (const json_lite::ParseError& e) {
        fail(source, "", e.what());
    }
    if (!doc.is_object()) fail(source, "", "a spin_model document is a JSON object");
    const Value* format = doc.find("format");
    if (!format || !format->is_string() || format->text != kFormat)
        fail(source, "", std::string("not a ") + kFormat + " document (\"format\" = " +
                             (format && format->is_string() ? "\"" + format->text + "\"" : "missing") + ")");
    if (doc.find("lattice"))
        fail(source, "",
             "this is the lattice form; spin_solver reads the explicit form. Expand it with the reference reader: "
             "python -c \"import spin_model as sm; sm.load('" + source + "').save('explicit.json')\"");
    static const std::set<std::string> keys = {"format", "name",   "energy_unit", "description", "meta",    "N",
                                               "S",      "bc",     "frames",      "terms",       "constant", "geometry"};
    for (const auto& [key, val] : doc.members) {
        (void)val;
        if (!keys.count(key)) fail(source, "", "unknown top-level key \"" + key + "\" for the explicit form");
    }
    if (const Value* v = doc.find("name")) m.name = v->text;          // a string, or a number's literal
    if (const Value* v = doc.find("energy_unit")) m.energy_unit = v->text;
    if (const Value* v = doc.find("meta"); v && !v->is_object()) fail(source, "meta", "\"meta\" is an object");

    const Value* N = doc.find("N");
    if (!N || !N->is_integer_literal() || N->text[0] == '-' || N->text == "0" || N->text.size() > 9)
        fail(source, "N", "N must be a positive integer");
    m.N = static_cast<size_t>(std::stoull(N->text));

    const Value* S = doc.find("S");
    if (!S) {
        m.twoS.assign(m.N, 1);
    } else if (S->is_array()) {
        if (S->items.size() != m.N)
            fail(source, "S", "S has " + std::to_string(S->items.size()) + " entries for N = " + std::to_string(m.N));
        for (size_t s = 0; s < m.N; ++s) m.twoS.push_back(two_s(S->items[s], source, "S[" + std::to_string(s) + "]"));
    } else {
        m.twoS.assign(m.N, two_s(*S, source, "S"));
    }

    if (const Value* bc = doc.find("bc")) {
        if (!bc->is_string() || (bc->text != "finite" && bc->text != "infinite"))
            fail(source, "bc", "bc must be \"finite\" or \"infinite\"");
        if (bc->text == "infinite")
            fail(source, "bc",
                 "an infinite model (\"bc\": \"infinite\") is the unit cell of an infinite chain; classical Monte "
                 "Carlo needs a finite cluster. Tile it first: spin_model.tile(model, ncells).save(path)");
    }

    if (const Value* fr = doc.find("frames"); fr && !fr->is_null()) {
        if (!fr->is_array() || fr->items.size() != m.N)
            fail(source, "frames", "frames is a list of one frame per site (N = " + std::to_string(m.N) + ")");
        for (size_t s = 0; s < m.N; ++s) m.frames.push_back(frame(fr->items[s], source, "frames[" + std::to_string(s) + "]"));
    }

    if (const Value* c = doc.find("constant")) m.constant = coefficient(*c, source, "constant");

    if (const Value* terms = doc.find("terms")) {
        if (!terms->is_array()) fail(source, "terms", "\"terms\" is a list");
        for (size_t k = 0; k < terms->items.size(); ++k)
            expand_term(terms->items[k], k, m, m.terms, m.global_frame_shortcuts);
    }
    for (const Product& p : m.terms)
        if (!std::isfinite(p.c.real()) || !std::isfinite(p.c.imag()))
            fail(source, "terms[" + std::to_string(p.term_index) + "]", "coefficient not finite");

    if (const Value* g = doc.find("geometry")) read_geometry(*g, m);
    return m;
}

Model read_model_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw ModelFileError("model_file '" + path + "': cannot open the file");
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!in.good() && !in.eof()) throw ModelFileError("model_file '" + path + "': read error");
    return parse_model(ss.str(), path);
}

// ---- canonical form and model hash -----------------------------------------------------------------------------

std::string canonical_json(const Model& m) {
    using Key = std::vector<std::pair<Op, size_t>>;
    std::map<Key, std::vector<cplx>> acc;
    std::vector<Key> order;   // keys in first-seen order (the result is sorted anyway)
    std::vector<cplx> constant_parts = {m.constant};
    for (const Product& t : m.terms) {
        std::vector<std::pair<cplx, Key>> partial = {{t.c, {}}};
        for (const Factor& f : t.ops) {
            if (f.op == Op::Id) continue;
            std::vector<std::pair<cplx, Key>> next;
            for (const auto& entry : partial) {
                const cplx pc = entry.first;
                const Key& pl = entry.second;
                auto add = [&](cplx c, Op o) {
                    Key k = pl;
                    k.push_back({o, f.site});
                    next.push_back({c, std::move(k)});
                };
                const double a = pc.real(), b = pc.imag();
                if (f.op == Op::Sx) {          // (S+ + S-)/2
                    add(cplx(a * 0.5, b * 0.5), Op::Sp);
                    add(cplx(a * 0.5, b * 0.5), Op::Sm);
                } else if (f.op == Op::Sy) {   // (S+ - S-)/(2i) = -i/2 S+ + i/2 S-
                    add(cplx(b * 0.5, -(a * 0.5)), Op::Sp);
                    add(cplx(-(b * 0.5), a * 0.5), Op::Sm);
                } else {
                    add(pc, f.op);
                }
            }
            partial.swap(next);
        }
        for (auto& [pc, pl] : partial) {
            std::stable_sort(pl.begin(), pl.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
            if (pl.empty()) {
                constant_parts.push_back(pc);
                continue;
            }
            bool vanishes = false;
            for (size_t i = 0; i < pl.size() && !vanishes;) {
                size_t j = i;
                std::vector<Op> fac;
                while (j < pl.size() && pl[j].second == pl[i].second) fac.push_back(pl[j++].first);
                if (fac.size() > 1 && vanishes_on_site(m.twoS[pl[i].second], fac)) vanishes = true;
                i = j;
            }
            if (vanishes) continue;
            auto it = acc.find(pl);
            if (it == acc.end()) {
                order.push_back(pl);
                acc.emplace(pl, std::vector<cplx>{pc});
            } else {
                it->second.push_back(pc);
            }
        }
    }
    struct Term {
        cplx c;
        Key key;
    };
    std::vector<Term> terms;
    for (const Key& k : order) {
        const cplx c = fsum_c(acc[k]);
        if (std::abs(c) > kCanonicalTol) terms.push_back({c, k});
    }
    // Sort by (sites, operator names), as Python compares lists.
    std::sort(terms.begin(), terms.end(), [](const Term& x, const Term& y) {
        std::vector<size_t> sx, sy;
        std::vector<std::string> ox, oy;
        for (const auto& f : x.key) {
            sx.push_back(f.second);
            ox.push_back(op_name(f.first));
        }
        for (const auto& f : y.key) {
            sy.push_back(f.second);
            oy.push_back(op_name(f.first));
        }
        if (sx != sy) return sx < sy;
        return ox < oy;
    });
    const cplx constant = fsum_c(constant_parts);
    std::string out = "{\"N\":" + std::to_string(m.N) + ",\"bc\":\"finite\",\"constant\":[" + py_repr(constant.real()) +
                      "," + py_repr(constant.imag()) + "],\"format\":\"" + kFormat + "\",\"terms\":[";
    for (size_t t = 0; t < terms.size(); ++t) {
        if (t) out += ",";
        out += "[" + py_repr(terms[t].c.real()) + "," + py_repr(terms[t].c.imag()) + ",[";
        for (size_t f = 0; f < terms[t].key.size(); ++f) {
            if (f) out += ",";
            out += "[\"" + std::string(op_name(terms[t].key[f].first)) + "\"," + std::to_string(terms[t].key[f].second) + "]";
        }
        out += "]]";
    }
    out += "],\"twoS\":[";
    for (size_t s = 0; s < m.N; ++s) out += (s ? "," : "") + std::to_string(m.twoS[s]);
    out += "]}";
    return out;
}

std::string model_hash(const Model& m) { return sha256_hex(canonical_json(m)); }

std::string sha256_hex(const std::string& msg) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::vector<uint8_t> data(msg.begin(), msg.end());
    const uint64_t bits = uint64_t(msg.size()) * 8u;
    data.push_back(0x80);
    while (data.size() % 64 != 56) data.push_back(0);
    for (int i = 7; i >= 0; --i) data.push_back(uint8_t(bits >> (8 * i)));
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < data.size(); off += 64) {
        uint32_t w[64];
        for (int t = 0; t < 16; ++t)
            w[t] = (uint32_t(data[off + 4 * t]) << 24) | (uint32_t(data[off + 4 * t + 1]) << 16) |
                   (uint32_t(data[off + 4 * t + 2]) << 8) | uint32_t(data[off + 4 * t + 3]);
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int t = 0; t < 64; ++t) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[t] + w[t];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (uint32_t x : h) os << std::setw(8) << x;
    return os.str();
}

// ---- classical limit -------------------------------------------------------------------------------------------

ClassicalModel classical_limit(const Model& m, LengthConvention convention) {
    ClassicalModel cm;
    cm.convention = convention;
    const size_t N = m.N;
    cm.lengths.resize(N);
    for (size_t s = 0; s < N; ++s) {
        const double S = m.S(s);
        cm.lengths[s] = (convention == LengthConvention::S) ? S : std::sqrt(S * (S + 1.0));
    }
    cm.uniform_length = m.uniform_S();
    cm.engine_spin_length = cm.uniform_length ? cm.lengths[0] : 1.0;
    std::vector<double> lambda(N);   // S_s = lambda_s * (engine spin s)
    for (size_t s = 0; s < N; ++s) lambda[s] = cm.uniform_length ? 1.0 : cm.lengths[s];

    std::vector<Eigen::Vector3cd> lin(N, Eigen::Vector3cd::Zero());
    std::vector<Eigen::Matrix3cd> ons(N, Eigen::Matrix3cd::Zero());
    std::map<std::pair<size_t, size_t>, Eigen::Matrix3cd> bil;
    std::map<std::array<size_t, 3>, std::array<Eigen::Matrix3cd, 3>> tri;
    std::vector<cplx> constant_parts = {m.constant};
    std::vector<std::string> refused;
    size_t n_refused = 0;

    for (const Product& p : m.terms) {
        ++cm.n_products;
        // Group the non-identity factors by site (classical components commute).
        std::map<size_t, std::vector<Op>> by_site;
        for (const Factor& f : p.ops)
            if (f.op != Op::Id) by_site[f.site].push_back(f.op);
        if (by_site.empty()) {
            constant_parts.push_back(p.c);
            continue;
        }
        size_t max_deg = 0;
        for (const auto& [s, ops] : by_site) max_deg = std::max(max_deg, ops.size());
        std::string why;
        if (by_site.size() == 1 && max_deg > 2)
            why = std::to_string(max_deg) + " factors on one site (the engine takes at most a quadratic single-ion term)";
        else if (by_site.size() > 1 && max_deg > 1)
            why = "a site appears more than once in a product of several spins (the engine takes each spin of a "
                  "multi-spin term to the first power)";
        else if (by_site.size() > 3)
            why = "a product of " + std::to_string(by_site.size()) +
                  " spins (the engine takes products of at most three spins)";
        if (!why.empty()) {
            if (++n_refused <= 12) refused.push_back(describe_product(p) + ": " + why);
            continue;
        }
        cplx c = p.c;
        for (const auto& [s, ops] : by_site)
            for (size_t k = 0; k < ops.size(); ++k) c *= lambda[s];
        auto it = by_site.begin();
        if (by_site.size() == 1) {
            const size_t s = it->first;
            const auto& ops = it->second;
            if (ops.size() == 1) lin[s] += c * component(ops[0]);
            else ons[s] += c * component(ops[0]) * component(ops[1]).transpose();
        } else if (by_site.size() == 2) {
            const size_t i = it->first;
            const Eigen::Vector3cd ui = component(it->second[0]);
            ++it;
            const size_t j = it->first;
            const Eigen::Vector3cd uj = component(it->second[0]);
            auto [pos, fresh] = bil.try_emplace({i, j}, Eigen::Matrix3cd::Zero());
            (void)fresh;
            pos->second += c * ui * uj.transpose();
        } else {
            std::array<size_t, 3> key;
            std::array<Eigen::Vector3cd, 3> u;
            for (int r = 0; r < 3; ++r, ++it) {
                key[size_t(r)] = it->first;
                u[size_t(r)] = component(it->second[0]);
            }
            auto [pos, fresh] = tri.try_emplace(key);
            if (fresh)
                for (auto& M : pos->second) M.setZero();
            for (int a = 0; a < 3; ++a)
                pos->second[size_t(a)] += (c * u[0](a)) * u[1] * u[2].transpose();
        }
    }
    if (n_refused > 0) {
        // One line per refused product; `spin_solver --support` reports the same lines as its reasons.
        if (n_refused > refused.size())
            refused.push_back("... and " + std::to_string(n_refused - refused.size()) + " more refused product(s)");
        std::string msg = m.source + ": " + std::to_string(n_refused) +
                          " product(s) cannot be treated by the classical engine. It takes a field (one factor on one "
                          "site), a single-ion term (two factors on one site), exchange (one factor on each of two "
                          "sites) and three-spin terms (one factor on each of three sites). Refused:";
        for (const std::string& r : refused) msg += "\n  " + r;
        throw ModelFileError(msg, refused);
    }

    // Real parts; the imaginary parts must vanish for a Hermitian H.
    double scale = std::abs(m.constant);
    for (size_t s = 0; s < N; ++s) {
        ons[s] = (0.5 * (ons[s] + ons[s].transpose())).eval();   // only the symmetric part enters S^T A S
        scale = std::max({scale, lin[s].cwiseAbs().maxCoeff(), ons[s].cwiseAbs().maxCoeff()});
    }
    for (const auto& [k, J] : bil) scale = std::max(scale, J.cwiseAbs().maxCoeff());
    for (const auto& [k, T] : tri)
        for (const auto& M : T) scale = std::max(scale, M.cwiseAbs().maxCoeff());
    const double tol = 1e-10 * std::max(scale, std::numeric_limits<double>::min());
    std::string bad;
    auto check_imag = [&](double im, const std::string& what) {
        if (std::abs(im) > tol && bad.empty()) bad = what + " has imaginary part " + fmt(im);
    };
    cm.linear.resize(N);
    cm.onsite.resize(N);
    for (size_t s = 0; s < N; ++s) {
        check_imag(lin[s].imag().cwiseAbs().maxCoeff(), "the linear (field) term of site " + std::to_string(s));
        check_imag(ons[s].imag().cwiseAbs().maxCoeff(), "the single-ion term of site " + std::to_string(s));
        cm.linear[s] = lin[s].real();
        cm.onsite[s] = ons[s].real();
    }
    for (const auto& [k, J] : bil) {
        check_imag(J.imag().cwiseAbs().maxCoeff(),
                   "the coupling of sites " + std::to_string(k.first) + ", " + std::to_string(k.second));
        cm.bilinear[k] = J.real();
    }
    for (const auto& [k, T] : tri) {
        std::array<Eigen::Matrix3d, 3> R;
        for (int a = 0; a < 3; ++a) {
            check_imag(T[size_t(a)].imag().cwiseAbs().maxCoeff(),
                       "the three-spin coupling of sites " + std::to_string(k[0]) + ", " + std::to_string(k[1]) + ", " +
                           std::to_string(k[2]));
            R[size_t(a)] = T[size_t(a)].real();
        }
        cm.trilinear[k] = R;
    }
    const cplx constant = fsum_c(constant_parts);
    check_imag(constant.imag(), "the constant");
    if (!bad.empty())
        throw ModelFileError(m.source + ": H is not Hermitian: in the classical limit " + bad +
                             " (check the \"hc\" partners and complex coefficients)");
    cm.constant = constant.real();
    return cm;
}

UnitCell make_unit_cell(const Model& m, const ClassicalModel& cm) {
    std::vector<Eigen::Vector3d> pos = m.positions;
    if (pos.size() != m.N) pos.assign(m.N, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> vec = m.cell_vectors;
    if (vec.size() != 3) vec = {Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector3d(0.0, 1.0, 0.0), Eigen::Vector3d(0.0, 0.0, 1.0)};
    UnitCell uc(3, m.N, pos, vec);
    for (size_t s = 0; s < m.N; ++s) {
        uc.set_field(SpinVector(-cm.linear[s]), s);   // engine: E = -B . S
        uc.set_onsite_interaction(SpinMatrix(cm.onsite[s]), s);
        if (!m.frames.empty()) uc.set_sublattice_frame(SpinMatrix(m.frames[s].transpose()), s);
    }
    for (const auto& [k, J] : cm.bilinear) uc.set_bilinear_interaction(SpinMatrix(J), k.first, k.second, Eigen::Vector3i::Zero());
    for (const auto& [k, T] : cm.trilinear) {
        SpinTensor3 K(3);
        for (int a = 0; a < 3; ++a) K[size_t(a)] = T[size_t(a)];
        uc.set_trilinear_interaction(K, k[0], k[1], k[2], Eigen::Vector3i::Zero(), Eigen::Vector3i::Zero());
    }
    return uc;
}

double classical_energy(const Model& m, const std::vector<Eigen::Vector3d>& directions, LengthConvention convention,
                        bool global) {
    if (directions.size() != m.N)
        throw ModelFileError("classical_energy: expected " + std::to_string(m.N) + " directions, got " +
                             std::to_string(directions.size()));
    std::vector<Eigen::Vector3d> v(m.N);
    double lmax = 0.0;
    for (size_t s = 0; s < m.N; ++s) {
        const double nrm = directions[s].norm();
        if (!(nrm > 1e-12)) throw ModelFileError("classical_energy: zero vector at site " + std::to_string(s));
        Eigen::Vector3d n = directions[s] / nrm;
        if (global && !m.frames.empty()) n = (m.frames[s] * n).eval();
        const double S = m.S(s);
        const double l = (convention == LengthConvention::S) ? S : std::sqrt(S * (S + 1.0));
        lmax = std::max(lmax, l);
        v[s] = l * n;
    }
    cplx E = m.constant;
    double coef_sum = 0.0;
    for (const Product& p : m.terms) {
        cplx prod = p.c;
        for (const Factor& f : p.ops) {
            const Eigen::Vector3d& x = v[f.site];
            switch (f.op) {
                case Op::Sx: prod *= x(0); break;
                case Op::Sy: prod *= x(1); break;
                case Op::Sz: prod *= x(2); break;
                case Op::Sp: prod *= cplx(x(0), x(1)); break;
                case Op::Sm: prod *= cplx(x(0), -x(1)); break;
                case Op::Id: break;
            }
        }
        E += prod;
        coef_sum += std::abs(p.c);
    }
    const double scale = 1.0 + coef_sum * lmax * lmax;
    if (std::abs(E.imag()) > 1e-9 * scale)
        throw ModelFileError("classical energy has an imaginary part " + fmt(E.imag()) + ": H is not Hermitian");
    return E.real();
}

std::vector<Eigen::Vector3d> engine_spins(const Model& m, const ClassicalModel& cm,
                                          const std::vector<Eigen::Vector3d>& directions_global) {
    if (directions_global.size() != m.N)
        throw ModelFileError("engine_spins: expected " + std::to_string(m.N) + " directions");
    std::vector<Eigen::Vector3d> out(m.N);
    for (size_t s = 0; s < m.N; ++s) {
        Eigen::Vector3d n = directions_global[s] / directions_global[s].norm();
        if (!m.frames.empty()) n = (m.frames[s] * n).eval();
        out[s] = cm.engine_spin_length * n;
    }
    return out;
}

std::string describe(const Model& m, const ClassicalModel& cm) {
    std::ostringstream os;
    os << "spin_model file " << m.source << ": model '" << m.name << "', " << m.N << " sites, energy unit '"
       << m.energy_unit << "'\n";
    os << "  model hash " << model_hash(m) << "\n";
    std::set<int> spins(m.twoS.begin(), m.twoS.end());
    os << "  S per site:";
    for (int t : spins) os << " " << (t % 2 ? std::to_string(t) + "/2" : std::to_string(t / 2));
    os << "; classical length convention " << length_convention_name(cm.convention) << " (|S_i| = "
       << (cm.convention == LengthConvention::S ? "S" : "sqrt(S(S+1))") << ")";
    if (!cm.uniform_length) os << ", lengths differ: engine spins are unit vectors, the lengths are in the couplings";
    os << "\n";
    size_t n_field = 0, n_onsite = 0;
    for (size_t s = 0; s < m.N; ++s) {
        n_field += cm.linear[s].cwiseAbs().maxCoeff() > 0.0;
        n_onsite += cm.onsite[s].cwiseAbs().maxCoeff() > 0.0;
    }
    os << "  " << cm.n_products << " products -> " << n_field << " site fields, " << n_onsite << " single-ion terms, "
       << cm.bilinear.size() << " exchange pairs, " << cm.trilinear.size() << " three-spin terms; constant "
       << fmt(cm.constant) << "\n";
    os << "  frames: " << (m.frames.empty() ? "none (local = global)" : "per site; spins are stored in local frames")
       << "; positions: " << (m.positions.empty() ? "not given (all at the origin)" : "from geometry.positions");
    if (m.global_frame_shortcuts)
        os << "\n  note: some shortcuts use \"frame\": \"global\"; the model hash is from this reader's rotation";
    return os.str();
}

}  // namespace spin_model
}  // namespace classical_spin
