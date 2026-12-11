// Developer: Sunghwan Yun
// Institution: KAERI

#ifndef OPENMC_TALLIES_FILTER_FISSION_PARENT_H
#define OPENMC_TALLIES_FILTER_FISSION_PARENT_H

#ifdef OPENMC_D1SF_METHOD_F

#include <cstddef> // for std::size_t
#include <functional> // for std::hash
#include <string>
#include <tuple>
#include <unordered_map>

#include "openmc/span.h"
#include "openmc/tallies/filter.h"
#include "openmc/vector.h"

namespace openmc {

//! Sparse five-axis key shared by both delayed-photon channels.
//! 다섯 축 키: 근원 ZAI, 반응 MT, 방출체 ZAI, 선, 입사 에너지 빈.
//! One correction factor is required per key, and the tags must be faithful.
using FissionParentTuple = std::tuple<int, int, int, int, int>;
inline constexpr int UNIFIED_FILTER_SCHEMA_VERSION = 1;
inline constexpr int UNIFIED_FILTER_KEY_ARITY = 5;

//! Hash every key axis; 모든 식별자 성분을 해시에 포함한다.
struct FissionParentTupleHash {
  std::size_t operator()(const FissionParentTuple& t) const noexcept
  {
    auto h0 = std::hash<int> {}(std::get<0>(t));
    auto h1 = std::hash<int> {}(std::get<1>(t));
    auto h2 = std::hash<int> {}(std::get<2>(t));
    auto h3 = std::hash<int> {}(std::get<3>(t));
    auto h4 = std::hash<int> {}(std::get<4>(t));
    std::size_t seed = h0;
    seed ^= h1 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    seed ^= h2 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    seed ^= h3 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    seed ^= h4 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    return seed;
  }
};

class FissionParentFilter : public Filter {
public:
  //----------------------------------------------------------------------------
  // Constructors, destructors

  ~FissionParentFilter() = default;

  //----------------------------------------------------------------------------
  // Methods

  std::string type_str() const override { return "fissionparent"; }
  FilterType type() const override { return FilterType::FISSION_PARENT; }

  //! Parse the XML `<bins>` text node as a flat int sequence of length
  //! 5 * N_active_tuples, grouped consecutively as
  //! (alpha_zai, reaction_mt, K_zai, L_idx, E_b_idx). Length not divisible by 5
  //! raises a fatal error. Require schema_version=1 and key_arity=5.
  //! 구형 스키마의 묵시적 재해석을 금지한다.
  void from_xml(pugi::xml_node node) override;

  //! Look up the particle's (alpha, r, K, L, E_b) tuple in `map_`.
  //! Sentinel -1 in any component (= "Method F metadata not set" per
  //! ParticleData defaults) yields no match; missing tuples (= not in
  //! user-specified bin list) yield no match. A hit appends the bin
  //! index with weight 1.0 — mirroring ChainStepFilter semantics.
  //!
  //! Any missing axis prevents attribution; 누락된 태그는 점수에 기여하지 않는다.
  void get_all_bins(const Particle& p, TallyEstimator estimator,
    FilterMatch& match) const override;

  //! Serialise the filter to a statepoint HDF5 group:
  //!   - base class writes type + n_bins
  //!   - this override writes a 5*N flat int dataset "bins" containing
  //!     (alpha_zai, reaction_mt, K_zai, L_idx, E_b_idx) tuples consecutively
  void to_statepoint(hid_t filter_group) const override;

  //! Human-readable label for tally pretty-print output.
  //! Format: "Fission Parent alpha=<alpha> r=<r> K=<K> L=<L> E_b=<E_b>"
  std::string text_label(int bin) const override;

  //----------------------------------------------------------------------------
  // Accessors

  const vector<FissionParentTuple>& bins() const { return bins_; }

  //! Populate bins_ + map_ from a sparse tuple sequence. Duplicate tuples
  //! overwrite earlier map entries (matches ChainStepFilter::set_bins
  //! semantics), with the later index becoming the canonical lookup
  //! target. n_bins_ is set to bins_.size() afterwards.
  void set_bins(span<const FissionParentTuple> bins);

protected:
  //----------------------------------------------------------------------------
  // Data members

  //! User-specified (alpha, r, K, L, E_b) tuples; ordered list.
  //! Storage is sparse: only tuples present in the user's bin specification
  //! occupy memory. The dense
  //! O(N_alpha * N_K * N_L * N_E) tensor is forbidden.
  vector<FissionParentTuple> bins_;

  //! Tuple -> bin_index lookup populated by `set_bins`. O(1) amortised
  //! lookup at every tally hit. Uses FissionParentTupleHash custom combiner
  //! (boost::hash_combine style) — no boost dependency.
  //! std::unordered_map is preferred over std::map because
  //! typical N_active_tuples ~ 1e4 makes hash O(1) faster than red-black
  //! tree O(log N); switching to std::map is a localised change if future
  //! profiling motivates it.
  std::unordered_map<FissionParentTuple, int, FissionParentTupleHash> map_;
};

} // namespace openmc

#endif // OPENMC_D1SF_METHOD_F
#endif // OPENMC_TALLIES_FILTER_FISSION_PARENT_H
