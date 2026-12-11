//! \file src/method_f_banking.cpp
//! \brief D1S-F Method F — implementation.
//!
//! Developer: Sunghwan Yun
//! Institution: KAERI
//!
//! See ``include/openmc/method_f_banking.h`` for the full design rationale.
//!
//! The entire translation unit body is guarded by
//! ``#ifdef OPENMC_D1SF_METHOD_F``. With the Method F flag OFF the file
//! compiles to an empty translation unit, preserving the D1SF-OFF and
//! Method D build digests bit-identically.
//!
//! 한국어
//! ------
//! D1S-F Method F 의 C++ 본체. 헤더에서 선언된 헬퍼와
//! 단일 C-API ``openmc_method_f_set_precompute`` 를 구현. 플래그 OFF
//! 시 본 파일은 빈 TU 로 컴파일되어 기존 SHA 를 그대로 유지.

#include "openmc/method_f_banking.h"

#ifdef OPENMC_D1SF_METHOD_F

#include <algorithm>     // std::upper_bound
#include <atomic>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <cctype>        // std::isalpha, std::isdigit, std::isupper, std::islower
#include <cstring>       // std::strlen
#include <mutex>         // std::mutex, std::lock_guard
#include <string>        // std::string
#include <tuple>         // std::tuple, std::get
#include <unordered_map> // std::unordered_map (sparse storage; mirrors FissionParentFilter)
#include <vector>        // std::vector

#include "openmc/capi.h"             // OPENMC_E_INVALID_ARGUMENT, OPENMC_E_DATA
#include "openmc/distribution_multi.h" // isotropic_direction
#include "openmc/error.h"            // set_errmsg
#include "openmc/nuclide.h"          // data::nuclides
#include "openmc/particle.h"         // Particle
#include "openmc/particle_data.h"    // SourceSite, ParticleData
#include "openmc/random_lcg.h"       // prn
#include "openmc/settings.h"         // settings::energy_cutoff
#include "openmc/constants.h"
#include "openmc/endf.h"
#include "openmc/reaction.h"
#include "openmc/simulation.h"

namespace openmc {
namespace method_f {

// ---------------------------------------------------------------------------
// Module-scope storage (populated once by openmc_method_f_set_precompute;
// read-only thereafter from collision sites).
//
// Sparse storage discipline mirrors the FissionParentFilter
// (filter_fission_parent.{h,cpp}) — std::unordered_map with
// custom hash combiner on integer tuples, no dense tensor.
// ---------------------------------------------------------------------------

//! Hash combiner for std::tuple<int, int>; mirrors the FissionParentFilter pattern.
struct PairHash {
  std::size_t operator()(const std::tuple<int, int>& t) const noexcept
  {
    auto h0 = std::hash<int> {}(std::get<0>(t));
    auto h1 = std::hash<int> {}(std::get<1>(t));
    std::size_t seed = h0;
    seed ^= h1 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    return seed;
  }
};

//! Hash combiner for std::tuple<int, int, int, int>; mirrors the FissionParentFilter.
struct QuadHash {
  std::size_t operator()(const std::tuple<int, int, int, int>& t) const noexcept
  {
    auto h0 = std::hash<int> {}(std::get<0>(t));
    auto h1 = std::hash<int> {}(std::get<1>(t));
    auto h2 = std::hash<int> {}(std::get<2>(t));
    auto h3 = std::hash<int> {}(std::get<3>(t));
    std::size_t seed = h0;
    seed ^= h1 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    seed ^= h2 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    seed ^= h3 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    return seed;
  }
};

namespace {

enum class PrecomputeMode : std::uint8_t { NONE, LEGACY, UNIFIED_V1 };

// Both installers and full-finalize cleanup use one lifetime transaction.
// Readers acquire this mode once, then use immutable storage until quiescent
// openmc_finalize clears the session.
std::atomic<PrecomputeMode> g_precompute_mode {PrecomputeMode::NONE};
std::mutex g_precompute_install_mutex;

using LegacyKey = std::tuple<int, int>;
using LegacyScalarMap = std::unordered_map<LegacyKey, double, PairHash>;
using LegacyCdfMap =
  std::unordered_map<LegacyKey, std::vector<double>, PairHash>;
using LegacySupportMap = std::unordered_map<LegacyKey,
  std::vector<std::tuple<int, int>>, PairHash>;

// Legacy effective banking tables.
LegacyScalarMap g_A_bar;
LegacyCdfMap g_sampling_cdf;
LegacySupportMap g_support_index;
LegacyScalarMap g_line_energy;
std::vector<double> g_energy_grid;

struct LegacyPrecomputeCandidate {
  LegacyScalarMap A_bar;
  LegacyCdfMap sampling_cdf;
  LegacySupportMap support_index;
  LegacyScalarMap line_energy;
  std::vector<double> energy_grid;
};

bool same_double_bits(double left, double right) noexcept
{
  std::uint64_t left_bits;
  std::uint64_t right_bits;
  static_assert(sizeof(left_bits) == sizeof(left), "unexpected double width");
  std::memcpy(&left_bits, &left, sizeof(left));
  std::memcpy(&right_bits, &right, sizeof(right));
  return left_bits == right_bits;
}

bool same_scalar_map_bits(
  const LegacyScalarMap& left, const LegacyScalarMap& right)
{
  if (left.size() != right.size())
    return false;
  for (const auto& item : left) {
    const auto found = right.find(item.first);
    if (found == right.end() || !same_double_bits(item.second, found->second))
      return false;
  }
  return true;
}

bool same_cdf_map_bits(
  const LegacyCdfMap& left, const LegacyCdfMap& right)
{
  if (left.size() != right.size())
    return false;
  for (const auto& item : left) {
    const auto found = right.find(item.first);
    if (found == right.end() || item.second.size() != found->second.size())
      return false;
    for (std::size_t i = 0; i < item.second.size(); ++i)
      if (!same_double_bits(item.second[i], found->second[i]))
        return false;
  }
  return true;
}

bool same_double_vector_bits(
  const std::vector<double>& left, const std::vector<double>& right) noexcept
{
  if (left.size() != right.size())
    return false;
  for (std::size_t i = 0; i < left.size(); ++i)
    if (!same_double_bits(left[i], right[i]))
      return false;
  return true;
}

bool same_legacy_aggregate(const LegacyPrecomputeCandidate& candidate)
{
  return same_scalar_map_bits(candidate.A_bar, g_A_bar) &&
         same_cdf_map_bits(candidate.sampling_cdf, g_sampling_cdf) &&
         candidate.support_index == g_support_index &&
         same_scalar_map_bits(candidate.line_energy, g_line_energy) &&
         same_double_vector_bits(candidate.energy_grid, g_energy_grid);
}

// Independent versioned storage; never reinterpret legacy keys.
// 버전별 저장소를 분리하여 기존 4축 키를 5축으로 재해석하지 않는다.
using GroupKey = std::tuple<int, int, int>;
using FullKey = std::tuple<int, int, int, int, int>;
using LineKey = std::tuple<int, int>;
struct UnifiedGroup {
  double envelope; // [photons/event]
  std::vector<double> cdf;
  std::vector<LineKey> support;
};
std::map<GroupKey, UnifiedGroup> g_unified_groups;
std::map<LineKey, double> g_unified_lines; // [eV]
std::vector<double> g_unified_grid; // [eV]
std::atomic<std::uint64_t> g_unified_unsupported {0};

} // namespace

// ---------------------------------------------------------------------------
// nuclide_name_to_zai — GNDS string ("U235", "Am242_m1") → Z*10000 + A*10 + m
// ---------------------------------------------------------------------------
//
// OpenMC ``Nuclide::name_`` is GNDS style: "<Element><A>" optionally
// followed by "_m<n>" for metastable. Element symbols are 1-2 letters,
// case as in periodic table ("H", "He", "Mn", "U", "Am", "Bk", ...).
//
// We hard-code the lookup rather than depend on OpenMC's internal
// chain-file element parser because: (1) this code runs at collision
// time, where every microsecond counts (no string allocations); (2) the
// element list is FIXED by physics — additions would happen at
// integer-Z extension; (3) matching the Python-side ``parse_gnds_name``
// is critical for ZAI tuple-key consistency.

namespace {

// Lookup table for Z (alphabetical first letter → list of (suffix, Z)).
// Compact form: scan the table linearly; 118 elements is fast enough.
struct ElementEntry {
  const char* symbol;
  int z;
};

constexpr ElementEntry ELEMENT_TABLE[] = {
  {"H", 1}, {"He", 2}, {"Li", 3}, {"Be", 4}, {"B", 5}, {"C", 6}, {"N", 7},
  {"O", 8}, {"F", 9}, {"Ne", 10}, {"Na", 11}, {"Mg", 12}, {"Al", 13},
  {"Si", 14}, {"P", 15}, {"S", 16}, {"Cl", 17}, {"Ar", 18}, {"K", 19},
  {"Ca", 20}, {"Sc", 21}, {"Ti", 22}, {"V", 23}, {"Cr", 24}, {"Mn", 25},
  {"Fe", 26}, {"Co", 27}, {"Ni", 28}, {"Cu", 29}, {"Zn", 30}, {"Ga", 31},
  {"Ge", 32}, {"As", 33}, {"Se", 34}, {"Br", 35}, {"Kr", 36}, {"Rb", 37},
  {"Sr", 38}, {"Y", 39}, {"Zr", 40}, {"Nb", 41}, {"Mo", 42}, {"Tc", 43},
  {"Ru", 44}, {"Rh", 45}, {"Pd", 46}, {"Ag", 47}, {"Cd", 48}, {"In", 49},
  {"Sn", 50}, {"Sb", 51}, {"Te", 52}, {"I", 53}, {"Xe", 54}, {"Cs", 55},
  {"Ba", 56}, {"La", 57}, {"Ce", 58}, {"Pr", 59}, {"Nd", 60}, {"Pm", 61},
  {"Sm", 62}, {"Eu", 63}, {"Gd", 64}, {"Tb", 65}, {"Dy", 66}, {"Ho", 67},
  {"Er", 68}, {"Tm", 69}, {"Yb", 70}, {"Lu", 71}, {"Hf", 72}, {"Ta", 73},
  {"W", 74}, {"Re", 75}, {"Os", 76}, {"Ir", 77}, {"Pt", 78}, {"Au", 79},
  {"Hg", 80}, {"Tl", 81}, {"Pb", 82}, {"Bi", 83}, {"Po", 84}, {"At", 85},
  {"Rn", 86}, {"Fr", 87}, {"Ra", 88}, {"Ac", 89}, {"Th", 90}, {"Pa", 91},
  {"U", 92}, {"Np", 93}, {"Pu", 94}, {"Am", 95}, {"Cm", 96}, {"Bk", 97},
  {"Cf", 98}, {"Es", 99}, {"Fm", 100}, {"Md", 101}, {"No", 102}, {"Lr", 103},
  {"Rf", 104}, {"Db", 105}, {"Sg", 106}, {"Bh", 107}, {"Hs", 108},
  {"Mt", 109}, {"Ds", 110}, {"Rg", 111}, {"Cn", 112}, {"Nh", 113},
  {"Fl", 114}, {"Mc", 115}, {"Lv", 116}, {"Ts", 117}, {"Og", 118}};

// Look up element symbol → Z; return the (Z, length_of_symbol) pair.
// Returns (-1, 0) if no match found.
std::pair<int, std::size_t> lookup_element(const char* s)
{
  // Try two-character first, then one-character.
  if (std::isupper(static_cast<unsigned char>(s[0])) &&
      std::islower(static_cast<unsigned char>(s[1]))) {
    char two[3] = {s[0], s[1], '\0'};
    for (const auto& e : ELEMENT_TABLE) {
      if (std::strlen(e.symbol) == 2 && e.symbol[0] == two[0] &&
          e.symbol[1] == two[1]) {
        return {e.z, 2};
      }
    }
  }
  // Single-letter element.
  if (std::isupper(static_cast<unsigned char>(s[0]))) {
    for (const auto& e : ELEMENT_TABLE) {
      if (std::strlen(e.symbol) == 1 && e.symbol[0] == s[0]) {
        return {e.z, 1};
      }
    }
  }
  return {-1, 0};
}

} // namespace

int nuclide_name_to_zai(const char* name)
{
  if (!name || name[0] == '\0')
    return -1;
  auto [Z, sym_len] = lookup_element(name);
  if (Z < 0)
    return -1;

  // Parse A (mass number).
  const char* p = name + sym_len;
  if (!std::isdigit(static_cast<unsigned char>(*p)))
    return -1;
  int A = 0;
  while (std::isdigit(static_cast<unsigned char>(*p))) {
    A = A * 10 + (*p - '0');
    ++p;
  }

  // Parse optional metastable suffix "_m<n>".
  int m = 0;
  if (*p == '_') {
    ++p;
    if (*p != 'm')
      return -1;
    ++p;
    if (!std::isdigit(static_cast<unsigned char>(*p)))
      return -1;
    while (std::isdigit(static_cast<unsigned char>(*p))) {
      m = m * 10 + (*p - '0');
      ++p;
    }
  }
  if (*p != '\0')
    return -1;

  return Z * 10000 + A * 10 + m;
}

// ---------------------------------------------------------------------------
// find_lower_bracket_bin
// ---------------------------------------------------------------------------

int find_lower_bracket_bin(double E, const double* grid, std::size_t n)
{
  if (n == 0 || grid == nullptr)
    return -1;
  if (E <= grid[0])
    return 0;
  if (E >= grid[n - 1])
    return static_cast<int>(n) - 1;
  // std::upper_bound finds the first ``i`` with ``grid[i] > E``; lower
  // bracketing bin index = i - 1.
  const double* it = std::upper_bound(grid, grid + n, E);
  return static_cast<int>(it - grid) - 1;
}

// ---------------------------------------------------------------------------
// inherit_to_last_bank
// ---------------------------------------------------------------------------

void inherit_to_last_bank(Particle& p, bool created)
{
  // (0) HARD GUARD on the paired create_secondary RESULT.
  //
  // ``Particle::create_secondary`` (src/particle.cpp) returns false and
  // pushes NOTHING when the secondary's energy is below
  // ``settings::energy_cutoff`` for its type; the secondary bank is LIFO
  // (Particle::from_source pops back()). So without this guard, a failed
  // create_secondary leaves ``secondary_bank().back()`` pointing at some
  // EARLIER, unrelated banked particle, and the five writes below would
  // mis-attribute that particle to a fission parent it never descended
  // from. In a simultaneous Method D + Method F build the victim can be a
  // Method D decay photon (chain_step >= 0), which would then score in
  // BOTH ChainStepFilter and FissionParentFilter — double attribution of
  // one physical particle to two delayed-photon methods.
  //
  // The realistic trigger is fluorescence: ``shell.binding_energy``
  // routinely falls below the default 1 keV photon cutoff in
  // ``PhotonInteraction::atomic_relaxation`` (src/photon.cpp), and
  // thick-target bremsstrahlung can clamp its sampled photon energy back
  // below the cutoff AFTER its own guard has already passed
  // (src/bremsstrahlung.cpp). The pre-condition is therefore NOT safe to
  // delegate to the caller, and this parameter has no default argument so
  // that every call site is forced by the compiler to supply it.
  //
  // Attribution-only: no particle is created, removed, re-weighted,
  // re-energised or re-directed here.
  if (!created)
    return;

  // (1) No-op if any tuple component is the -1 sentinel (= "not
  // Method-F-tagged" — preserves FissionParentFilter sentinel discipline at
  // filter_fission_parent.cpp:L113 fallthrough).
  if (p.fission_parent_alpha() < 0 || p.reaction_mt() < 0 || p.fission_product_K() < 0 ||
      p.fission_line_L() < 0 || p.incident_energy_bin() < 0) {
    return;
  }

  // (2) Defensive: ``created == true`` already implies a non-empty bank,
  // but the emptiness check is retained so the function stays total.
  if (p.secondary_bank().empty())
    return;
  auto& site = p.secondary_bank().back();
  site.fission_parent_alpha = p.fission_parent_alpha();
  site.reaction_mt = p.reaction_mt();
  site.fission_product_K = p.fission_product_K();
  site.fission_line_L = p.fission_line_L();
  site.incident_energy_bin = p.incident_energy_bin();
}

// ---------------------------------------------------------------------------
// bank_decay_photons — Site A implementation (8-step Case A)
// ---------------------------------------------------------------------------

void bank_decay_photons(Particle& p, int i_nuclide)
{
  const auto mode = g_precompute_mode.load(std::memory_order_acquire);
  if (mode == PrecomputeMode::UNIFIED_V1) {
    if (i_nuclide < 0 ||
        static_cast<std::size_t>(i_nuclide) >= data::nuclides.size())
      throw std::invalid_argument("Unified fission: invalid nuclide index");
    const auto& micro = p.neutron_xs(i_nuclide);
    bank_unified_collision(p, i_nuclide,
      nuclide_name_to_zai(data::nuclides[i_nuclide]->name_.c_str()),
      micro.total, {{N_FISSION, micro.fission}});
    return;
  }
  // (0) Skip silently if precompute not installed. Permits Method F
  // builds without an installed table (e.g., during unit testing or
  // when the user has not configured Method F banking yet) to behave as no-op.
  if (mode != PrecomputeMode::LEGACY)
    return;

  // (1) Resolve α = ZAI of fissioning parent.
  if (i_nuclide < 0 ||
      static_cast<std::size_t>(i_nuclide) >= data::nuclides.size())
    return;
  const int alpha_zai = nuclide_name_to_zai(data::nuclides[i_nuclide]->name_.c_str());
  if (alpha_zai < 0)
    return;

  // (2) Resolve E_b_idx via lower-bracketing lookup on broadcast grid.
  const int E_b_idx = find_lower_bracket_bin(
    p.E(), g_energy_grid.data(), g_energy_grid.size());
  if (E_b_idx < 0)
    return;

  // (3) Branch correction C = sigma_f / sigma_t.
  //
  // ------------------------------------------------------------------
  // The collision-sampler conditioning audit of the Python package
  // defines the branch correction as the physical probability of the
  // banked branch over the probability with which the banking site is
  // entered, C = P^phys / q. For this hook in OpenMC 0.15.3 with a
  // continuous-energy library:
  //
  //   At this hook:
  //     - nuclide selection (sample_nuclide, physics.cpp:L494) is analog
  //       over partial macroscopic total cross sections
  //       => q_alpha = P_alpha^phys => C_alpha = 1
  //     - whether the neutron fissions is not sampled before this banking:
  //       the hook in sample_neutron_reaction runs at every collision with
  //       a fissionable nuclide whose sigma_f > 0
  //       => q_{f|alpha} = 1, P_{f|alpha}^phys = sigma_{f,alpha}/sigma_{t,alpha}
  //          => C_{f|alpha} = sigma_{f,alpha}/sigma_{t,alpha}
  //     - combined: w_n^eff = w_n * sigma_f / sigma_t (the factor C below).
  //
  // Survival biasing adjusts the neutron weight in the absorption step,
  // after this hook, so the photon is banked from the pre-absorption
  // weight; no variance-reduction setting enters C. The Python audit scaffold
  // labels a run 'analog' (no survival biasing, no weight windows) or
  // 'A.ii' (either on), and prepare_fission_dose_tallies refuses an
  // 'A.ii' model; the label is not read here.
  //
  // With a schema-1 (unified) table installed, the first branch of this
  // function hands the collision to bank_unified_collision, whose weight
  // w_n * kappa / q * envelope has kappa = sigma_f / sigma_t and q = 1
  // for the one fission option: the same factor C.
  //
  // No correction table is looked up and no interpolation is performed
  // for C: it is computed from the cross sections of this collision
  // (the guards below bank nothing when sigma_t or sigma_f is not
  // positive).
  //
  // TODO(branch correction): write_method_f_audit_log of the Python
  //           package records, for a schema-0 table, the factor 1.0
  //           (ANALOG_BRANCH_CORRECTION_FACTOR) and the non_analog_status
  //           DEFERRED. Those record fields are not the factor C applied
  //           below; the C++ banking does not read them.
  //
  // 한국어: 분기 보정 C = sigma_f / sigma_t. 핵분열성 핵종과의 모든 충돌에서
  // 이 hook 이 실행되므로 진입 확률은 q = 1, 물리 확률은 sigma_f / sigma_t
  // 이다. 분산저감 설정과 Python 진단 라벨은 C 를 바꾸지 않는다.
  // ------------------------------------------------------------------
  //
  //! NON-ANALOG (expected-value fission) branch correction
  //! C = sigma_f/sigma_t.
  //!
  //! OpenMC enters this banking path PER FISSIONABLE COLLISION in
  //! expected-value fission mode, NOT per analog fission EVENT: at
  //! physics.cpp sample_neutron_reaction the fission block runs whenever
  //! ``nuc->fissionable_ && neutron_xs.fission > 0`` and, per the OpenMC
  //! comment there, "while a fission reaction is sampled, it never actually
  //! 'happens', i.e. the weight of the particle does not change". The
  //! tracked neutron continues to its (scatter/capture) reaction below;
  //! create_fission_sites already banks the EXPECTED fission neutrons
  //! (carrying sigma_f/sigma_t). The Method F delayed-photon banking must
  //! therefore carry the SAME per-collision fission probability
  //! C = sigma_{f,alpha}/sigma_{t,alpha} for the selected nuclide so that
  //! the EXPECTED banked photon yield per source neutron equals
  //! (fissions/source-neutron)*A_bar, not (fissionable collisions/
  //! source-neutron)*A_bar. Without C the absolute source over-counts by
  //! Sigma_t/Sigma_f (~95x in a fast homogeneous fuel benchmark;
  //! observed 68x absolute overprediction = ~95x x k_eff, reproduced to
  //! ~1.5% by 27.61 fissionable collisions/sp x nu_bar). This is the
  //! expected-value fission branch correction. It applies ONLY to
  //! Method F photon banking weight; it does NOT alter neutron transport,
  //! fission sampling, or Method D. 한국어: 충돌당 fission 확률 sigma_f/
  //! sigma_t 를 banking weight 에 포함 (expected-value fission 경로 보정).
  const double sigma_f = p.neutron_xs(i_nuclide).fission;
  const double sigma_t = p.neutron_xs(i_nuclide).total;
  if (sigma_t <= 0.0)
    return; // guard: division safety (no banking if total xs nonpositive)
  if (sigma_f <= 0.0)
    return; // guard: not fissioning at this collision -> no decay-photon source
  const double C = sigma_f / sigma_t;
  // w_n^eff = w_n * C with the expected-value fission
  // branch correction C = sigma_f/sigma_t, computed on the line above
  // from the cross sections of the selected nuclide.
  const double w_n_eff = p.wgt() * C;

  // (4) Look up Ā^α(E_b_idx) and sampling CDF + support.
  const auto key_ae = std::make_tuple(alpha_zai, E_b_idx);
  auto it_a = g_A_bar.find(key_ae);
  if (it_a == g_A_bar.end())
    return; // α not in precompute scope (mixed-material safety)
  const double A_bar_at = it_a->second;
  if (A_bar_at <= 0.0)
    return; // no support at this (α, E_b)

  auto it_c = g_sampling_cdf.find(key_ae);
  auto it_s = g_support_index.find(key_ae);
  if (it_c == g_sampling_cdf.end() || it_s == g_support_index.end())
    return; // defensive: precompute integrity violation
  const auto& cdf = it_c->second;
  const auto& support = it_s->second;
  if (cdf.empty() || support.empty() || cdf.size() != support.size())
    return;

  // (5) Sample (K, L) by CDF inversion.
  const double u = prn(p.current_seed());
  auto it_cdf = std::upper_bound(cdf.begin(), cdf.end(), u);
  std::size_t idx = static_cast<std::size_t>(it_cdf - cdf.begin());
  if (idx >= support.size())
    idx = support.size() - 1; // round-off safety
  const auto [K_zai, L_idx] = support[idx];

  // (6) Photon energy E_γ = deterministic line energy from the precompute.
  auto it_line = g_line_energy.find(std::make_tuple(K_zai, L_idx));
  if (it_line == g_line_energy.end())
    return; // defensive: K/L not in lines dict (precompute integrity violation)
  const double E_gamma = it_line->second;

  // Photon cutoff check (mirrors create_secondary at particle.cpp:L80).
  const int photon_idx = static_cast<int>(ParticleType::photon);
  if (E_gamma < settings::energy_cutoff[photon_idx])
    return;

  // (7) Sample isotropic direction.
  Direction u_dir = isotropic_direction(p.current_seed());

  // (8) Compute base weight w = w_n_eff * Ā^α(E_b), where w_n_eff was
  // computed at step (3) as w_n * C with C = sigma_f / sigma_t: the
  // banked weight is p.wgt() * (sigma_f / sigma_t) * A_bar_at, with
  // A_bar_at in photons per fission of the selected nuclide.
  const double w_base = w_n_eff * A_bar_at;

  // (9) Bank photon. Method D's pattern (sample_secondary_photons at
  // physics.cpp:L1217) calls ``p.create_secondary(wgt, u, E, photon)``
  // and then tags ``secondary_bank().back()``. We do the same, plus
  // the five-axis metadata write (which only the Method F SourceSite
  // extension at particle_data.h L538-541 supports).
  const bool ok = p.create_secondary(w_base, u_dir, E_gamma, ParticleType::photon);
  if (!ok)
    return; // energy cutoff (shouldn't reach here given check above; defensive)
  auto& site = p.secondary_bank().back();
  // D1S-F: decay-photon clock origin. A Method-F photon is emitted
  // by an activated nucleus decaying at/after a cooling time; its transport
  // clock starts at its OWN birth, NOT the prompt fission neutron's
  // accumulated transport time that create_secondary copied via
  // bank.time = time(). Reset to 0 so a photon time_cutoff measures the
  // photon's own time-of-flight (the fixture's 100-cm-equivalent cutoff).
  // The cooling time is carried by the precompute a_KL coefficients, not the
  // transport clock; the five-axis metadata written below is unchanged.
  site.time = 0.0;
  // parent_nuclide carries OpenMC's existing "host nuclide" convention
  // — populated for consistency with the Method D sample_secondary_photons
  // pattern at L1221. The Method F five-axis fields are the operative
  // metadata for FissionParentFilter binning.
  site.parent_nuclide = i_nuclide;
  site.fission_parent_alpha = alpha_zai;
  site.reaction_mt = N_FISSION;
  site.fission_product_K = K_zai;
  site.fission_line_L = L_idx;
  site.incident_energy_bin = E_b_idx;
}

bool unified_precompute_installed()
{
  return g_precompute_mode.load(std::memory_order_acquire) ==
         PrecomputeMode::UNIFIED_V1;
}

std::uint64_t unified_unsupported_collisions()
{
  return g_unified_unsupported.load(std::memory_order_relaxed);
}

void clear_method_f_precompute()
{
  // Full finalize ends either install lifetime. All collision readers are
  // quiescent at this boundary; openmc_simulation_finalize does not clear it.
  std::lock_guard<std::mutex> lock(g_precompute_install_mutex);
  g_A_bar.clear();
  g_sampling_cdf.clear();
  g_support_index.clear();
  g_line_energy.clear();
  g_energy_grid.clear();
  g_unified_groups.clear();
  g_unified_lines.clear();
  g_unified_grid.clear();
  g_unified_unsupported.store(0, std::memory_order_relaxed);
  g_precompute_mode.store(PrecomputeMode::NONE, std::memory_order_release);
}

bool bank_unified_collision(Particle& p, int i_nuclide, int alpha_zai,
  double sigma_total, const std::vector<ReactionRate>& rates)
{
  // Guard precedes all RNG and particle mutations. / 기존 경로 보존.
  if (g_precompute_mode.load(std::memory_order_acquire) !=
      PrecomputeMode::UNIFIED_V1)
    return false;
  if (alpha_zai <= 0 || i_nuclide < 0 || !std::isfinite(sigma_total) ||
      sigma_total < 0.0 || !std::isfinite(p.wgt()) || p.wgt() < 0.0 ||
      !std::isfinite(p.E()))
    throw std::invalid_argument("Unified collision: invalid physical input");

  struct Option {
    const UnifiedGroup* group;
    int mt;
    int bin;
    double kappa; // physical reactions/collision, NOT proposal probability
  };
  std::vector<Option> options;
  std::set<int> seen;
  bool represented = false;
  for (const auto& rate : rates) {
    if (rate.mt <= 0 || !std::isfinite(rate.sigma) || rate.sigma < 0.0 ||
        !seen.insert(rate.mt).second ||
        (is_fission(rate.mt) && rate.mt != N_FISSION))
      throw std::invalid_argument("Unified collision: invalid/duplicate MT rate");
    const int bin = rate.mt == N_FISSION ? find_lower_bracket_bin(
      p.E(), g_unified_grid.data(), g_unified_grid.size()) : 0;
    const auto it = g_unified_groups.find({alpha_zai, rate.mt, bin});
    if (it == g_unified_groups.end())
      continue;
    represented = true;
    if (sigma_total > 0.0 && rate.sigma > 0.0 && it->second.envelope > 0.0)
      options.push_back({&it->second, rate.mt, bin, rate.sigma / sigma_total});
  }
  if (!represented)
    g_unified_unsupported.fetch_add(1, std::memory_order_relaxed);
  if (options.empty() || p.wgt() == 0.0)
    return true; // legitimate zero/scope result; never fall back to the walker

  // Expectation: production proposal q_r = 1 / n_active (uniform).
  // 물리적 분기와 다른 제안분포의 역확률을 정확히 한 번 보상한다.
  // Single fission group is enumerated (q=1); no extra reaction draw.
  const double proposal = 1.0 / static_cast<double>(options.size());
  std::size_t choice = 0;
  if (options.size() > 1)
    choice = std::min(static_cast<std::size_t>(
      prn(p.current_seed()) * options.size()), options.size() - 1);
  const auto& selected = options[choice];
  const double compensated = selected.kappa / proposal;
  // No eigenvalue factor on a decay-photon weight. The
  // weight is the k-free collision estimator of reaction rate x photons per event,
  // as in R2S, for activation and fission roots alike; an external source-restoration
  // check remains required. 고유값 모드에서도 붕괴광자 무게에 keff 를 곱하지 않는다.
  const double weight = p.wgt() * compensated * selected.group->envelope;
  if (!std::isfinite(weight))
    throw std::overflow_error("Unified collision: nonfinite photon weight");

  // Line draw uses the same frozen group's envelope as bank weight.
  // 딸핵 분기는 이미 씨앗에 있으므로 다시 곱하지 않는다.
  const auto& group = *selected.group;
  const double draw = prn(p.current_seed());
  const std::size_t line_index = std::min(static_cast<std::size_t>(
    std::upper_bound(group.cdf.begin(), group.cdf.end(), draw) - group.cdf.begin()),
    group.support.size() - 1);
  const auto [emitter, line] = group.support[line_index];
  const double energy = g_unified_lines.at({emitter, line}); // [eV]
  if (energy < settings::energy_cutoff[static_cast<int>(ParticleType::photon)])
    return true;
  const Direction direction = isotropic_direction(p.current_seed());
  if (!p.create_secondary(weight, direction, energy, ParticleType::photon))
    return true;
  auto& site = p.secondary_bank().back();
  site.time = 0.0; // [s], delayed photon's own transport birth
  site.parent_nuclide = i_nuclide;
  site.fission_parent_alpha = alpha_zai;
  site.reaction_mt = selected.mt;
  site.fission_product_K = emitter;
  site.fission_line_L = line;
  site.incident_energy_bin = selected.bin;
  // Terminal source-particles/s is applied once in post-processing to this k-free weight.
  // 절대 선원 정규화는 후처리에서 한 번만 적용하며 선원 복원 검증은 별도이다.
  return true;
}

bool bank_activation_decay_photons(Particle& p, int i_nuclide)
{
  if (g_precompute_mode.load(std::memory_order_acquire) !=
      PrecomputeMode::UNIFIED_V1)
    return false;
  if (i_nuclide < 0 ||
      static_cast<std::size_t>(i_nuclide) >= data::nuclides.size())
    throw std::invalid_argument("Unified activation: invalid nuclide index");
  const auto& nuc = data::nuclides[i_nuclide];
  const auto& micro = p.neutron_xs(i_nuclide);
  const int alpha = nuclide_name_to_zai(nuc->name_.c_str());
  std::vector<const Reaction*> reactions;
  reactions.reserve(nuc->reactions_.size());
  for (const auto& rx : nuc->reactions_)
    reactions.push_back(rx.get());
  return bank_activation_decay_photons(p, i_nuclide, alpha, micro, reactions);
}

bool bank_activation_decay_photons(Particle& p, int i_nuclide, int alpha,
  const NuclideMicroXS& micro, const std::vector<const Reaction*>& reactions)
{
  if (g_precompute_mode.load(std::memory_order_acquire) !=
      PrecomputeMode::UNIFIED_V1)
    return false;
  std::vector<ReactionRate> rates;
  // Evaluated physical microscopic xs, not photon-product yield*xs.
  // 표에 있는 비핵분열 반응만 선택하며 생성물 제안 분기는 사용하지 않는다.
  for (const auto* rx : reactions) {
    if (rx == nullptr)
      throw std::invalid_argument("Unified activation: missing reaction");
    if (is_fission(rx->mt_) ||
        g_unified_groups.count({alpha, rx->mt_, 0}) == 0)
      continue;
    // Use the same collision-conditioned numerator as
    // tally_scoring.cpp::get_nuclide_xs. URR capture is sampled, not dilute.
    // Nuclide::calculate_xs sets multipole grid indices to -1 and represents
    // only capture among nonfission depletion reactions. Never index xs_[-1].
    // URR 포획은 표본 캐시를 사용하고 다중극 영역에서 표를 참조하지 않는다.
    double sigma;
    if (micro.use_ptable && rx->mt_ == N_GAMMA)
      sigma = micro.absorption - micro.fission;
    else if (micro.index_temp >= 0)
      sigma = rx->xs(micro);
    else
      sigma = rx->mt_ == N_GAMMA ? micro.absorption - micro.fission : 0.0;
    rates.push_back({rx->mt_, sigma});
  }
  return bank_unified_collision(p, i_nuclide, alpha, micro.total, rates);
}

} // namespace method_f
} // namespace openmc

// ---------------------------------------------------------------------------
// C-API entry — openmc_method_f_set_precompute
// ---------------------------------------------------------------------------

using openmc::method_f::g_A_bar;
using openmc::method_f::g_energy_grid;
using openmc::method_f::g_line_energy;
using openmc::method_f::g_precompute_install_mutex;
using openmc::method_f::g_precompute_mode;
using openmc::method_f::g_sampling_cdf;
using openmc::method_f::g_support_index;
using openmc::method_f::LegacyPrecomputeCandidate;
using openmc::method_f::PrecomputeMode;
using openmc::method_f::same_legacy_aggregate;

extern "C" int openmc_method_f_set_precompute(
  int n_factors,            // unused by banking (factors are consumed by the correction step);
  const int* factors_keys,  // accepted for forward compatibility (the correction wrapper
  const double* factors_values, // already broadcasts them at apply_correction time)
  int n_cooling,
  int n_a_bar,
  const int* a_bar_keys,
  const double* a_bar_values,
  int n_cdf_total,
  const int* cdf_offsets,
  const double* cdf_values,
  const int* support_keys,
  int n_lines,
  const int* lines_keys,
  const double* lines_values,
  int n_grid,
  const double* grid_eV)
{
  if (g_precompute_mode.load(std::memory_order_acquire) ==
      PrecomputeMode::UNIFIED_V1) {
    openmc::set_errmsg("Legacy table cannot replace installed unified v1 table");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  // Suppress unused-parameter warnings; factors arrays are consumed by the
  // Python apply_fission_yield_correction. Banking only needs
  // A_bar / sampling_cdf / support_index / lines / energy_grid.
  (void)n_factors;
  (void)factors_keys;
  (void)factors_values;
  (void)n_cooling;

  // Defensive input validation.
  if (n_a_bar < 0 || n_cdf_total < 0 || n_lines < 0 || n_grid < 0) {
    openmc::set_errmsg(
      "openmc_method_f_set_precompute: negative array length");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  if (n_grid > 0 && grid_eV == nullptr) {
    openmc::set_errmsg("openmc_method_f_set_precompute: grid_eV is null");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  if (n_a_bar > 0 &&
      (a_bar_keys == nullptr || a_bar_values == nullptr ||
        cdf_offsets == nullptr)) {
    openmc::set_errmsg(
      "openmc_method_f_set_precompute: a_bar / cdf arrays null");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  if (n_cdf_total > 0 &&
      (cdf_values == nullptr || support_keys == nullptr)) {
    openmc::set_errmsg(
      "openmc_method_f_set_precompute: cdf_values or support_keys null");
    return OPENMC_E_INVALID_ARGUMENT;
  }
  if (n_lines > 0 && (lines_keys == nullptr || lines_values == nullptr)) {
    openmc::set_errmsg("openmc_method_f_set_precompute: lines arrays null");
    return OPENMC_E_INVALID_ARGUMENT;
  }

  // Build the complete effective banking aggregate in local storage. No
  // session state changes until validation succeeds and the shared mode lock is
  // held. The ignored factors/n_cooling arrays are intentionally not identity
  // operands because legacy banking never consumes them.
  try {
    LegacyPrecomputeCandidate candidate;

    // (1) Preserve the legacy nondecreasing energy-grid acceptance rule.
    if (n_grid > 0)
      candidate.energy_grid.assign(grid_eV, grid_eV + n_grid);
    for (int i = 1; i < n_grid; ++i) {
      if (candidate.energy_grid[i] < candidate.energy_grid[i - 1]) {
        openmc::set_errmsg(
          "openmc_method_f_set_precompute: energy_grid is not ascending");
        return OPENMC_E_DATA;
      }
    }

    // (2) A_bar dict.
    for (int i = 0; i < n_a_bar; ++i) {
      const int alpha = a_bar_keys[2 * i];
      const int E_b = a_bar_keys[2 * i + 1];
      candidate.A_bar[std::make_tuple(alpha, E_b)] = a_bar_values[i];
    }

    // (3) sampling_cdf + support_index via CSR-style offsets.
    for (int i = 0; i < n_a_bar; ++i) {
      const int alpha = a_bar_keys[2 * i];
      const int E_b = a_bar_keys[2 * i + 1];
      const int start = cdf_offsets[i];
      const int end = cdf_offsets[i + 1];
      if (start < 0 || end < start || end > n_cdf_total) {
        openmc::set_errmsg(
          "openmc_method_f_set_precompute: cdf_offsets invalid");
        return OPENMC_E_DATA;
      }
      const auto key = std::make_tuple(alpha, E_b);
      std::vector<double> cdf_vec;
      if (end > start)
        cdf_vec.assign(cdf_values + start, cdf_values + end);
      std::vector<std::tuple<int, int>> sup_vec;
      sup_vec.reserve(end - start);
      for (int j = start; j < end; ++j)
        sup_vec.emplace_back(support_keys[2 * j], support_keys[2 * j + 1]);
      candidate.sampling_cdf.emplace(key, std::move(cdf_vec));
      candidate.support_index.emplace(key, std::move(sup_vec));
    }

    // (4) Line energies.
    for (int i = 0; i < n_lines; ++i) {
      const int K = lines_keys[2 * i];
      const int L = lines_keys[2 * i + 1];
      candidate.line_energy[std::make_tuple(K, L)] = lines_values[i];
    }

    std::lock_guard<std::mutex> lock(g_precompute_install_mutex);
    const auto mode = g_precompute_mode.load(std::memory_order_relaxed);
    if (mode == PrecomputeMode::UNIFIED_V1) {
      openmc::set_errmsg(
        "Legacy table cannot replace installed unified v1 table");
      return OPENMC_E_INVALID_ARGUMENT;
    }
    if (mode == PrecomputeMode::LEGACY) {
      if (same_legacy_aggregate(candidate))
        return 0;
      openmc::set_errmsg(
        "Legacy table cannot replace installed legacy table "
        "with different banking aggregate");
      return OPENMC_E_INVALID_ARGUMENT;
    }

    g_A_bar.swap(candidate.A_bar);
    g_sampling_cdf.swap(candidate.sampling_cdf);
    g_support_index.swap(candidate.support_index);
    g_line_energy.swap(candidate.line_energy);
    g_energy_grid.swap(candidate.energy_grid);
    g_precompute_mode.store(PrecomputeMode::LEGACY, std::memory_order_release);
    return 0;
  } catch (const std::exception& error) {
    openmc::set_errmsg(error.what());
    return OPENMC_E_INVALID_ARGUMENT;
  }
}

extern "C" int openmc_unified_set_precompute_v1(
  int n_factors, const int* factors_keys, const double* factors_values,
  int n_cooling, int n_a_bar, const int* a_bar_keys,
  const double* a_bar_values, int n_cdf_total, const int* cdf_offsets,
  const double* cdf_values, const int* support_keys, int n_lines,
  const int* lines_keys, const double* lines_values,
  int n_grid, const double* grid_eV)
{
  using namespace openmc::method_f;
  // Validate into local storage before publishing readiness.
  // 실패한 설치는 활성화 상태나 기존 저장소를 변경하지 않는다.
  std::lock_guard<std::mutex> lock(g_precompute_install_mutex);
  const auto fail = [](const char* reason) {
    openmc::set_errmsg(reason);
    return OPENMC_E_INVALID_ARGUMENT;
  };
  if (g_precompute_mode.load(std::memory_order_relaxed) !=
      PrecomputeMode::NONE)
    return fail("Unified v1: one table install per initialized runtime");
  if (n_factors < 0 || n_cooling <= 0 || n_a_bar < 0 || n_cdf_total < 0 ||
      n_lines < 0 || n_grid < 0)
    return fail("Unified v1: invalid array length");
  if ((n_factors && (!factors_keys || !factors_values)) ||
      (n_a_bar && (!a_bar_keys || !a_bar_values || !cdf_offsets)) ||
      (n_cdf_total && (!cdf_values || !support_keys)) ||
      (n_lines && (!lines_keys || !lines_values)) || (n_grid && !grid_eV))
    return fail("Unified v1: required array is missing");
  if ((!n_a_bar && (n_factors || n_cdf_total)) ||
      (n_a_bar && (cdf_offsets[0] != 0 || cdf_offsets[n_a_bar] != n_cdf_total)))
    return fail("Unified v1: offsets do not span support");
  try {
    std::vector<double> grid;
    if (n_grid)
      grid.assign(grid_eV, grid_eV + n_grid);
    for (std::size_t i = 0; i < grid.size(); ++i)
      if (!std::isfinite(grid[i]) || grid[i] < 0.0 ||
          (i && grid[i] <= grid[i - 1]))
        return fail("Unified v1: energy grid must be finite and increasing");
    std::map<LineKey, double> lines;
    for (int i = 0; i < n_lines; ++i) {
      const auto offset = static_cast<std::size_t>(i) * 2;
      if (lines_keys[offset] <= 0 || lines_keys[offset + 1] < 0 ||
          !std::isfinite(lines_values[i]) || lines_values[i] < 0.0 ||
          !lines.emplace(LineKey{lines_keys[offset], lines_keys[offset + 1]},
            lines_values[i]).second)
        return fail("Unified v1: invalid or duplicate line");
    }
    std::map<GroupKey, UnifiedGroup> groups;
    std::set<FullKey> expected_factors;
    for (int i = 0; i < n_a_bar; ++i) {
      const auto offset = static_cast<std::size_t>(i) * 3;
      const int alpha = a_bar_keys[offset];
      const int mt = a_bar_keys[offset + 1];
      const int bin = a_bar_keys[offset + 2];
      const int start = cdf_offsets[i];
      const int end = cdf_offsets[i + 1];
      const double envelope = a_bar_values[i];
      if (alpha <= 0 || mt <= 0 || bin < 0 ||
          (openmc::is_fission(mt) && mt != openmc::N_FISSION) ||
          (mt == openmc::N_FISSION ? bin >= n_grid : bin != 0) ||
          !std::isfinite(envelope) || envelope < 0.0 || start < 0 ||
          end < start || end > n_cdf_total ||
          ((start == end) != (envelope == 0.0)))
        return fail("Unified v1: invalid group, envelope, or offsets");
      UnifiedGroup group {envelope, {}, {}};
      double previous = 0.0;
      std::set<LineKey> unique_lines;
      for (int j = start; j < end; ++j) {
        const auto line_offset = static_cast<std::size_t>(j) * 2;
        const LineKey line {support_keys[line_offset], support_keys[line_offset + 1]};
        const double value = cdf_values[j];
        if (!std::isfinite(value) || value <= previous || value > 1.0 ||
            lines.count(line) == 0 || !unique_lines.insert(line).second)
          return fail("Unified v1: invalid CDF or missing/duplicate support line");
        previous = value;
        group.cdf.push_back(value);
        group.support.push_back(line);
        expected_factors.emplace(alpha, mt, std::get<0>(line), std::get<1>(line), bin);
      }
      if (start != end && previous != 1.0)
        return fail("Unified v1: CDF must end at exactly one");
      if (!groups.emplace(GroupKey{alpha, mt, bin}, std::move(group)).second)
        return fail("Unified v1: duplicate group key");
    }
    std::set<FullKey> actual_factors;
    for (int i = 0; i < n_factors; ++i) {
      const auto offset = static_cast<std::size_t>(i) * 5;
      const FullKey key {factors_keys[offset], factors_keys[offset + 1],
        factors_keys[offset + 2], factors_keys[offset + 3], factors_keys[offset + 4]};
      if (!expected_factors.count(key) || !actual_factors.insert(key).second)
        return fail("Unified v1: factor key missing from support or duplicated");
      for (int j = 0; j < n_cooling; ++j)
        if (!std::isfinite(factors_values[static_cast<std::size_t>(i) * n_cooling + j]))
          return fail("Unified v1: nonfinite correction factor");
    }
    if (actual_factors != expected_factors)
      return fail("Unified v1: factor coverage differs from frozen support");
    g_unified_grid.swap(grid);
    g_unified_lines.swap(lines);
    g_unified_groups.swap(groups);
    g_precompute_mode.store(
      PrecomputeMode::UNIFIED_V1, std::memory_order_release);
    return 0;
  } catch (const std::exception& error) {
    openmc::set_errmsg(error.what());
    return OPENMC_E_INVALID_ARGUMENT;
  }
}

#else // !OPENMC_D1SF_METHOD_F

// Method F flag OFF: the TU is intentionally empty so D1SF-OFF and
// Method D builds emit byte-identical libopenmc.so (verified by
// sha256sum).

#endif // OPENMC_D1SF_METHOD_F
