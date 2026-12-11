// Unified photon banking: actual installed producer.
// 실제 광자 은행 경로의 단위 시험. Independent coupled review is separate.
// Frozen before execution: 4096 draws/root route; per-record tolerance 1e-12.
// These check implementation records, not a physics acceptance threshold.
//
// Developer: Sunghwan Yun
// Institution: KAERI
#ifdef OPENMC_D1SF_METHOD_F

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "openmc/constants.h"
#include "openmc/geometry.h"
#include "openmc/hdf5_interface.h"
#include "openmc/method_f_banking.h"
#include "openmc/nuclide.h"
#include "openmc/particle.h"
#include "openmc/reaction.h"
#include "openmc/settings.h"
#include "openmc/simulation.h"

using namespace openmc;

namespace {
constexpr int N_DRAWS = 4096;
constexpr double RECORD_TOLERANCE = 1.e-12;
constexpr int ALPHA_A = 922350;
constexpr int ALPHA_B = 942390;

// keff values of the eigenvalue-mode arms below: they bracket the campaign's k range, and
// 1 + 2^-20 is the planted size (a keff factor that small moves 1.6 by 1.5e-6).
// keff 값 집합; 1 + 2^-20 은 심은 결함 크기이다.
constexpr int N_K = 3;
const double K_VALUES[N_K] = {1.4, 0.741, 1. + std::ldexp(1., -20)};

// Batch states (settings::n_inactive, simulation::current_batch): before
// any batch, the last inactive batch, the first active batch (current_batch =
// n_inactive + 1) and a later active batch, so that a keff factor gated on the
// batch is seen. 배치 상태: 시작 전, 마지막 비활성, 첫 활성, 이후 활성 배치.
struct BatchState {
  std::int32_t n_inactive;
  int current_batch;
  const char* label;
};
const BatchState BATCH_STATES[] = {{0, 0, "before batches"},
  {3, 3, "last inactive"}, {3, 4, "first active"}, {3, 6, "later active"}};

// Frozen before execution: draws on the activation entry route per run mode,
// batch state and k. With two equiprobable options, 64 draws miss one with
// probability 2^-63; the seeds are fixed, so every run draws the same sequence.
// 활성화 진입점 경로의 모드·배치·k 당 추출 횟수 (실행 전 고정).
constexpr int N_ENTRY_DRAWS = 64;

// Group envelopes [photons/event], energies [eV]. / 군 포락선과 광자 에너지.
const int GROUPS[] = {ALPHA_A, 18, 0, ALPHA_B, 18, 0,
  ALPHA_A, 102, 0, ALPHA_A, 103, 0, ALPHA_B, 102, 0};
const double ENVELOPES[] = {5., 9., 4., 7., 0.};
const int OFFSETS[] = {0, 2, 4, 6, 8, 8};
const double CDFS[] = {.2, 1., .3, 1., .25, 1., .6, 1.};
const int SUPPORT[] = {531350, 0, 531350, 1, 541350, 0, 541350, 1,
  270600, 0, 270600, 1, 280630, 0, 280630, 1};
const double ENERGIES[] = {1.e5, 2.e5, 3.e5, 4.e5, 5.e5, 6.e5, 7.e5, 8.e5};
const double GRID[] = {1.e6};
const int FACTOR_KEYS[] = {
  ALPHA_A,18,531350,0,0, ALPHA_A,18,531350,1,0,
  ALPHA_B,18,541350,0,0, ALPHA_B,18,541350,1,0,
  ALPHA_A,102,270600,0,0, ALPHA_A,102,270600,1,0,
  ALPHA_A,103,280630,0,0, ALPHA_A,103,280630,1,0};
const double FACTORS[] = {.2, 1.3, .7, .4, .8, 1.4, .9, .1};

int install(const int* offsets = OFFSETS, const double* cdf = CDFS,
  const int* factor_keys = FACTOR_KEYS, const double* factors = FACTORS)
{
  return openmc_unified_set_precompute_v1(8, factor_keys, factors, 1,
    5, GROUPS, ENVELOPES, 8, offsets, cdf, SUPPORT,
    8, SUPPORT, ENERGIES, 1, GRID);
}

struct RestoreSettings {
  RunMode mode = settings::run_mode;
  bool ce = settings::run_CE;
  double cutoff = settings::energy_cutoff[static_cast<int>(ParticleType::photon)];
  double keff = simulation::keff;
  int coordinates = model::n_coord_levels;
  std::int32_t n_inactive = settings::n_inactive;
  int batch = simulation::current_batch;
  ~RestoreSettings()
  {
    settings::run_mode = mode;
    settings::run_CE = ce;
    settings::energy_cutoff[static_cast<int>(ParticleType::photon)] = cutoff;
    simulation::keff = keff;
    model::n_coord_levels = coordinates;
    settings::n_inactive = n_inactive;
    simulation::current_batch = batch;
  }
};

//! Set every eigenvalue-state variable a decay-photon weight could read.
//! 붕괴광자 무게가 읽을 수 있는 고유값 상태(모드, 배치, keff)를 설정한다.
void set_transport_state(RunMode mode, const BatchState& state, double k)
{
  settings::run_mode = mode;
  settings::n_inactive = state.n_inactive;
  simulation::current_batch = state.current_batch;
  simulation::keff = k;
}

//! IEEE 754 bit pattern of a weight (bit-for-bit comparison). / 무게의 비트 패턴.
std::uint64_t bits_of(double x)
{
  std::uint64_t bits = 0;
  std::memcpy(&bits, &x, sizeof x);
  return bits;
}

//! Weight with a given bit pattern. / 비트 패턴의 무게.
double weight_of(std::uint64_t bits)
{
  double x = 0.;
  std::memcpy(&x, &bits, sizeof x);
  return x;
}

//! Owner of an HDF5 identifier. / HDF5 식별자 소유자.
struct H5Handle {
  hid_t id;
  herr_t (*close)(hid_t);
  ~H5Handle() { if (id >= 0) close(id); }
};

//! Genuine Reaction fixture with an in-memory HDF5 constructor. / 메모리 반응 자료.
Reaction make_reaction(int mt, double smooth_xs)
{
  H5Handle access {H5Pcreate(H5P_FILE_ACCESS), H5Pclose};
  REQUIRE(access.id >= 0);
  REQUIRE(H5Pset_fapl_core(access.id, 65536, false) >= 0);
  // The core driver's backing_store=false prevents any filesystem output.
  H5Handle file {H5Fcreate("reaction-memory", H5F_ACC_TRUNC,
    H5P_DEFAULT, access.id), H5Fclose};
  REQUIRE(file.id >= 0);
  write_attribute(file.id, "Q_value", 0.0);
  write_attribute(file.id, "mt", mt);
  write_attribute(file.id, "center_of_mass", 0);
  Reaction reaction(file.id, {}, "ReactionFixture");
  reaction.xs_.push_back({0, {smooth_xs, smooth_xs}}); // [barn]
  return reaction;
}

//! Nuclide fixture for the fission entry bank_decay_photons, which reads only
//! the nuclide name (-> parent ZAI) and the particle's cross-section cache.
//! The genuine constructor runs in VOLUME mode, where it stops after the
//! identity attributes; in-memory HDF5 file, no filesystem output. The nuclide
//! is removed again when the fixture leaves scope.
//! 핵분열 진입점 시험용 최소 핵종: 실제 생성자를 VOLUME 모드로 호출해 식별 속성만 읽는다.
struct NuclideFixture {
  std::size_t index = data::nuclides.size();
  NuclideFixture(const char* name, int Z, int A, double awr)
  {
    H5Handle access {H5Pcreate(H5P_FILE_ACCESS), H5Pclose};
    REQUIRE(access.id >= 0);
    REQUIRE(H5Pset_fapl_core(access.id, 65536, false) >= 0);
    // STRONG: closing the file also releases the group the VOLUME branch opens.
    REQUIRE(H5Pset_fclose_degree(access.id, H5F_CLOSE_STRONG) >= 0);
    H5Handle file {H5Fcreate("nuclide-memory", H5F_ACC_TRUNC,
      H5P_DEFAULT, access.id), H5Fclose};
    REQUIRE(file.id >= 0);
    H5Handle group {create_group(file.id, name), H5Gclose};
    write_attribute(group.id, "Z", Z);
    write_attribute(group.id, "A", A);
    write_attribute(group.id, "metastable", 0);
    write_attribute(group.id, "atomic_weight_ratio", awr); // [-]
    H5Handle reactions {create_group(group.id, "reactions"), H5Gclose};
    const RunMode mode = settings::run_mode;
    settings::run_mode = RunMode::VOLUME;
    data::nuclides.push_back(
      std::make_unique<Nuclide>(group.id, std::vector<double> {}));
    settings::run_mode = mode;
  }
  NuclideFixture(const NuclideFixture&) = delete;
  NuclideFixture& operator=(const NuclideFixture&) = delete;
  ~NuclideFixture()
  {
    while (data::nuclides.size() > index)
      data::nuclides.pop_back();
  }
};
}

TEST_CASE("Unified collision producer: validated ABI and compensated bank")
{
  RestoreSettings restore;
  settings::run_mode = RunMode::FIXED_SOURCE;
  settings::run_CE = true;
  settings::energy_cutoff[static_cast<int>(ParticleType::photon)] = 0.;
  model::n_coord_levels = 1;
  Particle p;
  p.stream() = STREAM_TRACKING;
  p.seeds(STREAM_TRACKING) = 17;
  p.wgt() = 2.;
  p.E() = 2.e6; // [eV]; fission endpoint clamp, activation always bin 0
  p.time() = 12.; // [s]; bank clock must reset
  p.r() = {0., 0., 0.};
  const auto initial_seed = *p.current_seed();
  REQUIRE_FALSE(method_f::bank_activation_decay_photons(p, -1));
  REQUIRE_FALSE(method_f::bank_unified_collision(p, 0, ALPHA_A, 10., {{102, 2.}}));
  REQUIRE(*p.current_seed() == initial_seed);
  REQUIRE(p.secondary_bank().empty());

  REQUIRE(install(OFFSETS, CDFS, FACTOR_KEYS, nullptr) != 0);
  const int bad_offsets[] = {1, 2, 4, 6, 8, 8};
  REQUIRE(install(bad_offsets) != 0);
  double bad_cdf[8];
  std::copy(std::begin(CDFS), std::end(CDFS), bad_cdf);
  bad_cdf[1] = .99;
  REQUIRE(install(OFFSETS, bad_cdf) != 0);
  int wrong_key[40];
  std::copy(std::begin(FACTOR_KEYS), std::end(FACTOR_KEYS), wrong_key);
  wrong_key[1] = 531350; // planted wrong-stride interpretation
  REQUIRE(install(OFFSETS, CDFS, wrong_key) != 0);
  REQUIRE_FALSE(method_f::unified_precompute_installed());
  REQUIRE(install() == 0);
  REQUIRE(install() != 0); // second installation must not silently succeed

  using Key = std::tuple<int,int,int,int,int>;
  std::map<Key, int> observed;
  for (int route = 0; route < 3; ++route) {
    const int alpha = route == 1 ? ALPHA_B : ALPHA_A;
    const std::vector<method_f::ReactionRate> rates = route == 2 ?
      std::vector<method_f::ReactionRate>{{102, 2.}, {103, 6.}} :
      std::vector<method_f::ReactionRate>{{18, route == 0 ? 3. : 4.}};
    for (int i = 0; i < N_DRAWS; ++i) {
      p.secondary_bank().clear();
      REQUIRE(method_f::bank_unified_collision(p, 0, alpha, 10., rates));
      REQUIRE(p.secondary_bank().size() == 1);
      const auto& bank = p.secondary_bank().back();
      REQUIRE(bank.fission_parent_alpha == alpha);
      REQUIRE(bank.incident_energy_bin == 0);
      REQUIRE(bank.time == 0.);
      const Key key {alpha, bank.reaction_mt, bank.fission_product_K,
        bank.fission_line_L, bank.incident_energy_bin};
      ++observed[key];
      int expected_group = route;
      if (route == 2)
        expected_group = bank.reaction_mt == 102 ? 2 : 3;
      REQUIRE(bank.reaction_mt == GROUPS[3 * expected_group + 1]);
      REQUIRE(bank.fission_product_K == SUPPORT[4 * expected_group]);
      REQUIRE((bank.fission_line_L == 0 || bank.fission_line_L == 1));
      REQUIRE(bank.E == ENERGIES[2 * expected_group + bank.fission_line_L]);
      // Fixed analytic per-record weights (not a copy of the producer formula).
      const double expected_weights[] = {3., 7.2, 3.2, 16.8};
      REQUIRE(std::abs(bank.wgt - expected_weights[expected_group]) < RECORD_TOLERANCE);
    }
  }
  REQUIRE(observed.size() == 8); // both fission parents, both MTs, every line

  // Regression via the SAME cache-to-bank route the real hook calls.
  // Frozen before evaluation: N_DRAWS and RECORD_TOLERANCE above are unchanged.
  // 실제 반응 객체와 표본 캐시를 통해 반응 선택과 광자 무게를 함께 검사한다.
  auto capture = make_reaction(N_GAMMA, 2.); // dilute/smooth value [barn]
  auto other = make_reaction(103, 6.); // [barn]
  const std::vector<const Reaction*> reactions {&capture, &other};
  NuclideMicroXS micro {};
  micro.total = 20.; // [barn], sampled total for the collision
  micro.absorption = 9.; // [barn]
  micro.fission = 1.; // [barn]; sampled capture=8, deliberately NOT smooth 2
  micro.index_temp = 0;
  micro.index_grid = 0;
  micro.interp_factor = .25;
  micro.use_ptable = true;
  std::map<int, int> urr_counts;
  for (int i = 0; i < N_DRAWS; ++i) {
    p.secondary_bank().clear();
    REQUIRE(method_f::bank_activation_decay_photons(p, 0, ALPHA_A, micro, reactions));
    REQUIRE(p.secondary_bank().size() == 1);
    const auto& bank = p.secondary_bank().back();
    ++urr_counts[bank.reaction_mt];
    REQUIRE((bank.reaction_mt == N_GAMMA || bank.reaction_mt == 103));
    const double expected = bank.reaction_mt == N_GAMMA ? 6.4 : 8.4;
    REQUIRE(std::abs(bank.wgt - expected) < RECORD_TOLERANCE);
  }
  REQUIRE(urr_counts[N_GAMMA] > 0);
  REQUIRE(urr_counts[103] > 0);

  micro.use_ptable = false;
  micro.index_temp = -1;
  micro.index_grid = -1;
  for (int i = 0; i < N_DRAWS; ++i) {
    p.secondary_bank().clear();
    REQUIRE(method_f::bank_activation_decay_photons(p, 0, ALPHA_A, micro, reactions));
    REQUIRE(p.secondary_bank().size() == 1);
    REQUIRE(p.secondary_bank().back().reaction_mt == N_GAMMA);
    REQUIRE(std::abs(p.secondary_bank().back().wgt - 3.2) < RECORD_TOLERANCE);
  }
  // Multipole has no other represented nonfission channel in the existing
  // transport model; zero capture must therefore be a no-bank, no-RNG result.
  micro.absorption = micro.fission;
  p.secondary_bank().clear();
  const auto multipole_zero_seed = *p.current_seed();
  REQUIRE(method_f::bank_activation_decay_photons(p, 0, ALPHA_A, micro, reactions));
  REQUIRE(p.secondary_bank().empty());
  REQUIRE(*p.current_seed() == multipole_zero_seed);

  // Direct activation root and direct fission root: in EIGENVALUE mode the
  // decay-photon weight carries no keff factor, in any batch state. Each
  // EIGENVALUE weight must equal the same input's FIXED_SOURCE weight (same k and
  // batch state) bit for bit and the analytic value (2 x 0.2 x 4 = 1.6;
  // 2 x 0.3 x 5 = 3.0) within RECORD_TOLERANCE. k = 1 + 2^-20 is the planted
  // size: a keff factor that small moves 1.6 by 1.5e-6, which both criteria
  // reject. The batch states include the first active batch, so a factor applied
  // in active batches only is seen. CHECK (not REQUIRE) so a defect is reported
  // for every route, batch state and k.
  // 고유값 모드의 붕괴광자 무게를 모든 배치 상태에서 고정선원 무게와 비트 단위로, 해석값과 허용오차로 비교한다.
  {
    RestoreSettings block_restore;
    const std::vector<method_f::ReactionRate> activation {{102, 2.}};
    const std::vector<method_f::ReactionRate> fission {{18, 3.}};
    const std::vector<method_f::ReactionRate>* route_rates[] = {&activation, &fission};
    const char* route_names[] = {"direct activation", "direct fission"};
    const double analytic[] = {1.6, 3.}; // analytic bank weights [-]
    for (int route = 0; route < 2; ++route) {
      for (const auto& state : BATCH_STATES) {
        for (int i_k = 0; i_k < N_K; ++i_k) {
          const double k = K_VALUES[i_k];
          set_transport_state(RunMode::FIXED_SOURCE, state, k);
          p.secondary_bank().clear();
          REQUIRE(method_f::bank_unified_collision(p, 0, ALPHA_A, 10., *route_rates[route]));
          REQUIRE(p.secondary_bank().size() == 1);
          const double fixed = p.secondary_bank().back().wgt;
          set_transport_state(RunMode::EIGENVALUE, state, k);
          p.secondary_bank().clear();
          REQUIRE(method_f::bank_unified_collision(p, 0, ALPHA_A, 10., *route_rates[route]));
          REQUIRE(p.secondary_bank().size() == 1);
          const double eigen = p.secondary_bank().back().wgt;
          const std::uint64_t fixed_bits = bits_of(fixed);
          const std::uint64_t eigen_bits = bits_of(eigen);
          const char* arm = route_names[route];
          const char* batch = state.label;
          CAPTURE(arm, batch, i_k, k, fixed_bits, eigen_bits);
          CHECK(eigen_bits == fixed_bits);
          CHECK(std::abs(eigen - analytic[route]) < RECORD_TOLERANCE);
          CHECK(std::abs(fixed - analytic[route]) < RECORD_TOLERANCE);
        }
      }
    }
  }

  // The activation production entry bank_activation_decay_photons
  // (the cache-to-bank route of the real hook; it builds the rates that reach
  // the weight) in EIGENVALUE mode, every batch state and k. A weight depends on
  // its MT only, so over N_ENTRY_DRAWS draws each MT must show one bit pattern,
  // the same in FIXED_SOURCE and EIGENVALUE, and its analytic value. URR (two
  // options, q = 1/2): capture 2 x (8/20) x 2 x 4 = 6.4, MT 103
  // 2 x (6/20) x 2 x 7 = 8.4; multipole (capture only): 2 x (8/20) x 4 = 3.2.
  // A keff factor entered on the rates, upstream of the weight line, is seen.
  // 활성화 생성 진입점(반응률을 만드는 경로)을 고유값 모드의 모든 배치 상태에서 검사한다.
  {
    RestoreSettings block_restore;
    struct EntryCase {
      const char* label;
      bool urr;
      int n_mt;
      int mt[2];
      double analytic[2]; // analytic bank weights [-]
    };
    const EntryCase entry_cases[] = {
      {"entry activation URR", true, 2, {N_GAMMA, 103}, {6.4, 8.4}},
      {"entry activation multipole", false, 1, {N_GAMMA, 0}, {3.2, 0.}}};
    using EntryBits = std::map<int, std::set<std::uint64_t>>;
    const auto entry_bits = [&]() {
      EntryBits bits;
      for (int i = 0; i < N_ENTRY_DRAWS; ++i) {
        p.secondary_bank().clear();
        REQUIRE(method_f::bank_activation_decay_photons(p, 0, ALPHA_A, micro, reactions));
        REQUIRE(p.secondary_bank().size() == 1);
        const auto& bank = p.secondary_bank().back();
        bits[bank.reaction_mt].insert(bits_of(bank.wgt));
      }
      return bits;
    };
    for (const auto& entry : entry_cases) {
      micro.total = 20.; // [barn]
      micro.absorption = 9.; // [barn]
      micro.fission = 1.; // [barn]; capture = absorption - fission = 8
      micro.use_ptable = entry.urr;
      micro.index_temp = entry.urr ? 0 : -1;
      micro.index_grid = entry.urr ? 0 : -1;
      micro.interp_factor = .25;
      for (const auto& state : BATCH_STATES) {
        for (int i_k = 0; i_k < N_K; ++i_k) {
          const double k = K_VALUES[i_k];
          set_transport_state(RunMode::FIXED_SOURCE, state, k);
          const EntryBits fixed = entry_bits();
          set_transport_state(RunMode::EIGENVALUE, state, k);
          const EntryBits eigen = entry_bits();
          const char* arm = entry.label;
          const char* batch = state.label;
          CAPTURE(arm, batch, i_k, k);
          CHECK(fixed.size() == static_cast<std::size_t>(entry.n_mt));
          CHECK(eigen.size() == static_cast<std::size_t>(entry.n_mt));
          for (int j = 0; j < entry.n_mt; ++j) {
            const int mt = entry.mt[j];
            const auto f = fixed.find(mt);
            const auto e = eigen.find(mt);
            const bool one_pattern = f != fixed.end() && e != eigen.end() &&
              f->second.size() == 1 && e->second.size() == 1;
            CAPTURE(mt);
            CHECK(one_pattern);
            if (!one_pattern)
              continue;
            const std::uint64_t fixed_bits = *f->second.begin();
            const std::uint64_t eigen_bits = *e->second.begin();
            CAPTURE(fixed_bits, eigen_bits);
            CHECK(eigen_bits == fixed_bits);
            CHECK(std::abs(weight_of(eigen_bits) - entry.analytic[j]) < RECORD_TOLERANCE);
            CHECK(std::abs(weight_of(fixed_bits) - entry.analytic[j]) < RECORD_TOLERANCE);
          }
        }
      }
    }
  }

  // The fission-product production entry bank_decay_photons. Its
  // weight is unchanged by the no-keff rule and carries no keff factor in any mode or batch
  // state: EIGENVALUE equals FIXED_SOURCE bit for bit and the analytic
  // 2 x (3/10) x 5 = 3.0. The entry reads data::nuclides, so a U235 fixture
  // (parent ZAI = ALPHA_A) is installed and a particle is built after it, which
  // sizes the particle's cross-section cache.
  // 핵분열 생성 진입점의 무게가 모든 모드·배치 상태에서 변하지 않음을 검사한다.
  {
    RestoreSettings block_restore;
    NuclideFixture u235 {"U235", 92, 235, 233.0248}; // AWR [-]
    const int i_u235 = static_cast<int>(u235.index);
    REQUIRE(data::nuclides.size() == u235.index + 1);
    REQUIRE(method_f::nuclide_name_to_zai(data::nuclides[i_u235]->name_.c_str()) == ALPHA_A);
    Particle q;
    q.stream() = STREAM_TRACKING;
    q.seeds(STREAM_TRACKING) = 23;
    q.wgt() = 2.;
    q.E() = 2.e6; // [eV]; fission endpoint clamp to bin 0
    q.time() = 12.; // [s]
    q.r() = {0., 0., 0.};
    q.neutron_xs(i_u235).total = 10.; // [barn]
    q.neutron_xs(i_u235).fission = 3.; // [barn]
    const auto fission_entry = [&]() {
      q.secondary_bank().clear();
      method_f::bank_decay_photons(q, i_u235);
      REQUIRE(q.secondary_bank().size() == 1);
      const auto& bank = q.secondary_bank().back();
      REQUIRE(bank.fission_parent_alpha == ALPHA_A);
      REQUIRE(bank.reaction_mt == N_FISSION);
      REQUIRE(bank.time == 0.);
      return bank.wgt;
    };
    const double analytic = 3.; // analytic bank weight [-]
    for (const auto& state : BATCH_STATES) {
      for (int i_k = 0; i_k < N_K; ++i_k) {
        const double k = K_VALUES[i_k];
        set_transport_state(RunMode::FIXED_SOURCE, state, k);
        const double fixed = fission_entry();
        set_transport_state(RunMode::EIGENVALUE, state, k);
        const double eigen = fission_entry();
        const std::uint64_t fixed_bits = bits_of(fixed);
        const std::uint64_t eigen_bits = bits_of(eigen);
        const char* arm = "entry fission";
        const char* batch = state.label;
        CAPTURE(arm, batch, i_k, k, fixed_bits, eigen_bits);
        CHECK(eigen_bits == fixed_bits);
        CHECK(std::abs(eigen - analytic) < RECORD_TOLERANCE);
        CHECK(std::abs(fixed - analytic) < RECORD_TOLERANCE);
      }
    }
  }

  p.secondary_bank().clear();
  const auto zero_seed = *p.current_seed();
  REQUIRE(method_f::bank_unified_collision(p, 0, ALPHA_A, 0., {{102, 0.}}));
  REQUIRE(method_f::bank_unified_collision(p, 0, ALPHA_B, 10., {{102, 1.}}));
  const auto unsupported = method_f::unified_unsupported_collisions();
  REQUIRE(method_f::bank_unified_collision(p, 0, 10010, 10., {{102, 1.}}));
  REQUIRE(method_f::unified_unsupported_collisions() == unsupported + 1);
  REQUIRE(p.secondary_bank().empty());
  REQUIRE(*p.current_seed() == zero_seed);
  REQUIRE_THROWS(method_f::bank_unified_collision(p, 0, ALPHA_A, 10.,
    {{102, std::numeric_limits<double>::quiet_NaN()}}));
  REQUIRE_THROWS(method_f::bank_unified_collision(p, 0, ALPHA_A, 10.,
    {{102, 1.}, {102, 1.}}));

  settings::energy_cutoff[static_cast<int>(ParticleType::photon)] = 1.e9;
  REQUIRE(method_f::bank_unified_collision(p, 0, ALPHA_A, 10., {{102, 2.}}));
  REQUIRE(p.secondary_bank().empty());
  settings::energy_cutoff[static_cast<int>(ParticleType::photon)] = 0.;
  // Failed creation must not overwrite an unrelated prior bank entry.
  p.secondary_bank().emplace_back();
  p.secondary_bank().back().reaction_mt = 99;
  p.fission_parent_alpha() = ALPHA_A;
  p.reaction_mt() = 102;
  p.fission_product_K() = 270600;
  p.fission_line_L() = 1;
  p.incident_energy_bin() = 0;
  settings::energy_cutoff[static_cast<int>(ParticleType::photon)] = 1.e9;
  const bool created = p.create_secondary(1., {0., 0., 1.}, 1., ParticleType::photon);
  REQUIRE_FALSE(created);
  method_f::inherit_to_last_bank(p, created);
  REQUIRE(p.secondary_bank().back().reaction_mt == 99);
  p.reaction_mt() = -1;
  method_f::inherit_to_last_bank(p, true);
  REQUIRE(p.secondary_bank().back().reaction_mt == 99);
  p.reaction_mt() = 102;
  method_f::inherit_to_last_bank(p, true);
  REQUIRE(p.secondary_bank().back().reaction_mt == 102);
  REQUIRE(p.secondary_bank().back().fission_product_K == 270600);
}
#endif
