/**
 * spin_model_file.h — read a `spin_model/1` model file (explicit form) and
 * build its classical limit as a spin_solver unit cell.
 *
 * The `spin_model/1` file is a JSON description of any spin Hamiltonian,
 * H = constant + Σ_t c_t O_t, each O_t a product of single-site spin
 * operators (S^x, S^y, S^z, S^+, S^-, identity) on any set of sites, with any
 * S per site and optional local frames. docs/SPIN_MODEL.md describes what
 * spin_solver reads; the file format itself is specified by the reference
 * reader `spin_model` (docs/spec.md there).
 *
 * Classical limit (the convention of spin_model's classical_energy):
 *   - every spin is a vector S_s = l_s n_s of fixed length, with
 *     l_s = S_s (LengthConvention::S, the default) or sqrt(S_s (S_s + 1))
 *     (LengthConvention::Quantum);
 *   - every operator becomes the matching component of that vector in the
 *     site's own frame: S^a -> S^a, S^± -> S^x ± i S^y, identity -> 1;
 *   - a product of operators becomes the product of the components (factors
 *     commute), and the energy of a Hermitian H is real.
 *
 * What the classical engine treats (anything else is refused, with the
 * terms listed): a product of
 *   - one factor on one site (a field),
 *   - two factors on one site (a single-ion term, S^T A S),
 *   - one factor on each of two sites (exchange, any 3 x 3 matrix),
 *   - one factor on each of three sites (a three-spin term, e.g. chirality).
 * Products of four or more spins (ring exchange), three or more factors on one
 * site, or a repeated site inside a multi-site product are refused.
 *
 * Only the explicit form is read here. A lattice-form file is refused with
 * the command that expands it (spin_model.load(path).save(out)).
 */
#pragma once

#include "classical_spin/core/unitcell.h"

#include <Eigen/Dense>

#include <array>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace classical_spin {
namespace spin_model {

/// The file is not valid `spin_model/1`, or it asks for something the
/// classical engine cannot do; the message says which and why.
class ModelFileError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
    /// An error that lists several obstacles (the refused products): the
    /// message holds each of `reasons` on its own line.
    ModelFileError(const std::string& what, std::vector<std::string> reasons)
        : std::invalid_argument(what),
          reasons_(std::make_shared<const std::vector<std::string>>(std::move(reasons))) {}
    /// One sentence per obstacle, each also in what(); empty when the message
    /// is a single reason.
    const std::vector<std::string>& reasons() const {
        static const std::vector<std::string> none;
        return reasons_ ? *reasons_ : none;
    }

private:
    std::shared_ptr<const std::vector<std::string>> reasons_;   // shared: copying an exception must not throw
};

inline constexpr const char* kFormat = "spin_model/1";
/// The release of the reference reader `spin_model` whose conventions (model
/// hash, classical energy) this reader follows; tests/data/spin_model was
/// written by it.
inline constexpr const char* kSpinModelVersion = "1.0.0";

/// Classical spin length: S (default) or the quantum length sqrt(S(S+1)).
enum class LengthConvention { S, Quantum };
LengthConvention parse_length_convention(const std::string& text);   // "S" or "quantum"
std::string length_convention_name(LengthConvention c);

enum class Op : uint8_t { Sx, Sy, Sz, Sp, Sm, Id };
const char* op_name(Op op);

struct Factor {
    Op op;
    size_t site;
};

/// One product c * O_1 O_2 ... as written in the file (shortcuts expanded).
struct Product {
    std::complex<double> c;
    std::vector<Factor> ops;
    size_t term_index = 0;   // the entry of "terms" it came from
};

/// A model in explicit form: spin_model's Model with the terms as written.
struct Model {
    std::string source;        // file path (for messages)
    std::string name;
    std::string energy_unit;
    size_t N = 0;
    std::vector<int> twoS;                   // 2 S per site
    std::vector<Product> terms;              // as written, shortcuts expanded into products
    std::complex<double> constant{0.0, 0.0};
    std::vector<Eigen::Matrix3d> frames;     // empty, or one rotation R per site (rows: local x, y, z in global axes)
    std::vector<Eigen::Vector3d> positions;  // empty, or geometry.positions (padded to 3D)
    std::vector<Eigen::Vector3d> cell_vectors;   // empty, or the cluster periods from geometry (padded to 3D)
    bool global_frame_shortcuts = false;     // some shortcut was written with "frame": "global"

    double S(size_t s) const { return twoS[s] / 2.0; }
    bool uniform_S() const;
};

/// Parse a model document (JSON text); `source` names it in messages.
Model parse_model(const std::string& json_text, const std::string& source = "<string>");
/// Read and parse a model file.
Model read_model_file(const std::string& path);

/// The canonical explicit form (spin_model docs/spec.md §4) as compact JSON,
/// and its SHA-256, the model hash every result records. For files written by
/// spin_model (terms as products) the hash equals spin_model's. A shortcut
/// written with "frame": "global" is rotated here in C++, which may round
/// differently from spin_model in the last bit; expand such files with
/// spin_model first when the hash must match across codes.
std::string canonical_json(const Model& m);
std::string model_hash(const Model& m);
std::string sha256_hex(const std::string& bytes);

/// The classical limit as engine couplings. The engine stores each spin in
/// its site's local frame, with length `engine_spin_length`.
struct ClassicalModel {
    LengthConvention convention = LengthConvention::S;
    std::vector<double> lengths;     // l_s
    double engine_spin_length = 1.0; // the common l_s, or 1 when the lengths differ
    bool uniform_length = true;      // false: l_s / engine_spin_length is folded into the couplings
    // E = constant + Σ_s linear_s · s_s + Σ_s s_s^T onsite_s s_s + Σ_{i<j} s_i^T J_ij s_j
    //     + Σ_{i<j<k} Σ_abc T_ijk[a](b, c) s_i^a s_j^b s_k^c, with s the engine spins.
    std::vector<Eigen::Vector3d> linear;
    std::vector<Eigen::Matrix3d> onsite;   // symmetric
    std::map<std::pair<size_t, size_t>, Eigen::Matrix3d> bilinear;
    std::map<std::array<size_t, 3>, std::array<Eigen::Matrix3d, 3>> trilinear;
    double constant = 0.0;
    size_t n_products = 0;           // products read (identity-only ones included)
};

/// Build the classical limit; throws ModelFileError listing every refused
/// term, or if the classical energy would not be real (H not Hermitian).
ClassicalModel classical_limit(const Model& m, LengthConvention convention);

/// The spin_solver unit cell of the model: one cell holding all N sites
/// (lattice_size 1 x 1 x 1), every coupling inside it; sublattice frame of
/// site s = R_s^T (S_global = F S_local). Field B = -linear (engine E = -B.S).
UnitCell make_unit_cell(const Model& m, const ClassicalModel& cm);

/// The classical energy of one configuration, evaluated term by term as
/// spin_model.classical_energy does: `directions` are N vectors (normalised
/// here), in global coordinates (global = true) or in the sites' own frames.
double classical_energy(const Model& m, const std::vector<Eigen::Vector3d>& directions, LengthConvention convention,
                        bool global = true);

/// Engine spins (local frame, engine length) for N directions in global coordinates.
std::vector<Eigen::Vector3d> engine_spins(const Model& m, const ClassicalModel& cm,
                                          const std::vector<Eigen::Vector3d>& directions_global);

/// A few lines describing the model and its classical limit (for logs).
std::string describe(const Model& m, const ClassicalModel& cm);

}  // namespace spin_model
}  // namespace classical_spin
