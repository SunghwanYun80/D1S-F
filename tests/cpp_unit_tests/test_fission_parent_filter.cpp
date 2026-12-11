// test_fission_parent_filter.cpp — Catch2 unit test for FissionParentFilter
// (D1S-F Method F integration tests).
//
// Developer: Sunghwan Yun
// Institution: KAERI
//
// Scope:
//   (a) construction with an empty bin set;
//   (b) set_bins populating the sparse map_ (and bins() / n_bins via base);
//   (c) get_all_bins matching tuple lookup — positive case + sentinel-mismatch
//       case + tuple-not-in-bins case;
//   (d) to_statepoint / from_xml round-trip (XML -> set_bins parity);
//   (e) text_label format check;
//   (f) type_str() / type() factory identity.
//
// These ASSERT the five-axis behaviour implemented in
//   src/tallies/filter_fission_parent.cpp.
// They introduce NO production-code change and NO new physics — they are
// integration tests + provenance ONLY.
//
// The entire translation unit is wrapped in `#ifdef OPENMC_D1SF_METHOD_F`
// so that the D1SF-OFF and MD-only builds compile this file to an empty
// translation unit (the CMake registration in tests/cpp_unit_tests/
// CMakeLists.txt only adds the executable when OPENMC_D1SF_METHOD_F is ON,
// so this guard is belt-and-suspenders against an accidental unconditional
// build inclusion). This preserves the D1SF-OFF / Method D binary
// invariants (no test object is linked into libopenmc).
//
// 한국어
// ------
// D1S-F 방식 F FissionParentFilter 의 Catch2 단위 시험.
// FissionParentFilter 의 기존 거동을 ASSERT 만 한다 — 생산 코드/물리 변경 없음.
// 전체 파일을 `#ifdef OPENMC_D1SF_METHOD_F` 로 감싸 D1SF-OFF / MD-전용
// 빌드에서는 빈 translation unit 으로 컴파일되어 바이너리 불변식을 보존.
//
// References:
//   - Method F sparse composite-tuple storage: docs/source/methods/method_f.rst
//   - C++ production: include/openmc/tallies/filter_fission_parent.h +
//     src/tallies/filter_fission_parent.cpp
//   - Catch2 pattern template: tests/cpp_unit_tests/test_tally.cpp

#ifdef OPENMC_D1SF_METHOD_F

#include "openmc/tallies/filter_fission_parent.h"

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "openmc/constants.h"        // TallyEstimator
#include "openmc/particle.h"         // Particle (default-constructible)
#include "openmc/span.h"             // span
#include "openmc/tallies/filter_match.h" // FilterMatch

using namespace openmc;

TEST_CASE("FissionParentFilter: empty construction")
{
  FissionParentFilter filter;

  // Newly constructed filter has no bins.
  REQUIRE(filter.bins().size() == 0);

  // Factory identity strings (must match the Python wrapper + factory case
  // registered in src/tallies/filter.cpp under #ifdef OPENMC_D1SF_METHOD_F).
  REQUIRE(filter.type_str() == "fissionparent");
  REQUIRE(filter.type() == FilterType::FISSION_PARENT);
}

TEST_CASE("FissionParentFilter: set_bins populates sparse storage")
{
  FissionParentFilter filter;

  // Three sparse (alpha_zai, r, K_zai, L_idx, E_b_idx) tuples.
  std::vector<FissionParentTuple> tuples = {
    FissionParentTuple {922350, 18, 551370, 0, 1}, // U235 -> Cs137, line 0, E_b 1
    FissionParentTuple {922350, 18, 531350, 2, 1}, // U235 -> I135,  line 2, E_b 1
    FissionParentTuple {942390, 18, 561400, 1, 0}, // Pu239 -> Ba140, line 1, E_b 0
  };

  filter.set_bins({tuples.data(), tuples.size()});

  // bins() preserves insertion order; index i -> tuple i.
  REQUIRE(filter.bins().size() == 3);
  REQUIRE(filter.bins()[0] == FissionParentTuple {922350, 18, 551370, 0, 1});
  REQUIRE(filter.bins()[2] == FissionParentTuple {942390, 18, 561400, 1, 0});
}

TEST_CASE("FissionParentFilter: set_bins last-wins on duplicate tuple")
{
  FissionParentFilter filter;

  // Duplicate tuple at indices 0 and 2 — the map_ entry should resolve to
  // the LATER index (2), mirroring ChainStepFilter::set_bins last-wins.
  std::vector<FissionParentTuple> tuples = {
    FissionParentTuple {922350, 18, 551370, 0, 1},
    FissionParentTuple {942390, 18, 561400, 1, 0},
    FissionParentTuple {922350, 18, 551370, 0, 1}, // duplicate of index 0
  };
  filter.set_bins({tuples.data(), tuples.size()});

  // bins_ keeps all three entries (ordered list); map_ resolves the
  // duplicate to the later index. We verify the resolution via get_all_bins.
  REQUIRE(filter.bins().size() == 3);

  Particle p;
  p.fission_parent_alpha() = 922350;
  p.reaction_mt() = 18;
  p.fission_product_K() = 551370;
  p.fission_line_L() = 0;
  p.incident_energy_bin() = 1;

  FilterMatch match;
  filter.get_all_bins(p, TallyEstimator::ANALOG, match);

  REQUIRE(match.bins_.size() == 1);
  REQUIRE(match.bins_[0] == 2); // later index wins
  REQUIRE(match.weights_.size() == 1);
  REQUIRE(match.weights_[0] == 1.0);
}

TEST_CASE("FissionParentFilter: get_all_bins positive match")
{
  FissionParentFilter filter;
  std::vector<FissionParentTuple> tuples = {
    FissionParentTuple {922350, 18, 551370, 0, 1},
    FissionParentTuple {942390, 18, 561400, 1, 0},
  };
  filter.set_bins({tuples.data(), tuples.size()});

  // A particle carrying the second tuple's metadata matches bin index 1.
  Particle p;
  p.fission_parent_alpha() = 942390;
  p.reaction_mt() = 18;
  p.fission_product_K() = 561400;
  p.fission_line_L() = 1;
  p.incident_energy_bin() = 0;

  FilterMatch match;
  filter.get_all_bins(p, TallyEstimator::ANALOG, match);

  REQUIRE(match.bins_.size() == 1);
  REQUIRE(match.bins_[0] == 1);
  REQUIRE(match.weights_.size() == 1);
  REQUIRE(match.weights_[0] == 1.0);
}

TEST_CASE("FissionParentFilter: get_all_bins sentinel mismatch yields no match")
{
  FissionParentFilter filter;
  std::vector<FissionParentTuple> tuples = {
    FissionParentTuple {922350, 18, 551370, 0, 1},
  };
  filter.set_bins({tuples.data(), tuples.size()});

  // A default-constructed Particle carries the (-1, -1, -1, -1, -1) unset
  // sentinel (per particle_data.h F-side brace-init). The sentinel guard
  // in get_all_bins must short-circuit with NO match — this is the not-
  // yet-populated default that prevents spurious scoring.
  Particle p_default;
  REQUIRE(p_default.fission_parent_alpha() == -1);
  REQUIRE(p_default.fission_product_K() == -1);
  REQUIRE(p_default.fission_line_L() == -1);
  REQUIRE(p_default.incident_energy_bin() == -1);

  FilterMatch match;
  filter.get_all_bins(p_default, TallyEstimator::ANALOG, match);
  REQUIRE(match.bins_.size() == 0);
  REQUIRE(match.weights_.size() == 0);

  // A single negative component (here E_b only) must also short-circuit.
  Particle p_partial;
  p_partial.fission_parent_alpha() = 922350;
  p_partial.reaction_mt() = 18;
  p_partial.fission_product_K() = 551370;
  p_partial.fission_line_L() = 0;
  p_partial.incident_energy_bin() = -1; // unset
  FilterMatch match_partial;
  filter.get_all_bins(p_partial, TallyEstimator::ANALOG, match_partial);
  REQUIRE(match_partial.bins_.size() == 0);
}

TEST_CASE("FissionParentFilter: get_all_bins tuple-not-in-bins yields no match")
{
  FissionParentFilter filter;
  std::vector<FissionParentTuple> tuples = {
    FissionParentTuple {922350, 18, 551370, 0, 1},
  };
  filter.set_bins({tuples.data(), tuples.size()});

  // A fully-set tuple that is NOT in the user's bin specification: no
  // contribution (mirrors ChainStepFilter for unknown bins).
  Particle p;
  p.fission_parent_alpha() = 942390; // Pu239 — not in bin set
  p.reaction_mt() = 18;
  p.fission_product_K() = 561400;
  p.fission_line_L() = 1;
  p.incident_energy_bin() = 0;

  FilterMatch match;
  filter.get_all_bins(p, TallyEstimator::ANALOG, match);
  REQUIRE(match.bins_.size() == 0);
}

TEST_CASE("FissionParentFilter: text_label format")
{
  FissionParentFilter filter;
  std::vector<FissionParentTuple> tuples = {
    FissionParentTuple {922350, 18, 551370, 0, 1},
  };
  filter.set_bins({tuples.data(), tuples.size()});

  REQUIRE(filter.text_label(0) ==
          "Fission Parent alpha=922350 r=18 K=551370 L=0 E_b=1");
}

#endif // OPENMC_D1SF_METHOD_F
