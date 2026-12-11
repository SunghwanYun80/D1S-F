// Developer: Sunghwan Yun
// Institution: KAERI

#ifndef OPENMC_TALLIES_FILTER_CHAIN_STEP_H
#define OPENMC_TALLIES_FILTER_CHAIN_STEP_H

#ifdef OPENMC_D1SF_METHOD_D

#include <string>
#include <unordered_map>

#include "openmc/span.h"
#include "openmc/tallies/filter.h"
#include "openmc/vector.h"

namespace openmc {

//==============================================================================
//! Bins events by chain-step index (Method D)
//!
//! D1S-F Method D introduces a per-(parent, n) source
//! identification tuple. This filter bins on the integer chain-step index n
//! that is propagated alongside `parent_nuclide` through the existing photon
//! secondary-bank inheritance chain. Structurally symmetric to
//! `ParentNuclideFilter` (`include/openmc/tallies/filter_parent_nuclide.h`),
//! but operates on integer bins (no `chain_nuclide_map` lookup needed).
//!
//! Method D users attach `ChainStepFilter` together with `ParentNuclideFilter`
//! + `ParticleFilter(['photon'])` to a tally; the post-processing routine
//! `apply_time_correction_method_d` then applies the per-(parent, n) Bateman
//! activity-correction matrix to recover the Method D estimator score.
//!
//! Default `chain_step_ = -1` on `ParticleData` (see particle_data.h:L524) is
//! the "unset" sentinel — it never matches any user-specified bin, so existing
//! photon populations without Method D metadata score nothing into this filter
//! (matches `ParentNuclideFilter`'s default-mismatch semantics).
//!
//! All declarations live inside `#ifdef OPENMC_D1SF_METHOD_D` so D1SF-OFF
//! builds see no new declarations and remain byte-identical to baseline.
//==============================================================================

class ChainStepFilter : public Filter {
public:
  //----------------------------------------------------------------------------
  // Constructors, destructors

  ~ChainStepFilter() = default;

  //----------------------------------------------------------------------------
  // Methods

  std::string type_str() const override { return "chainstep"; }
  FilterType type() const override { return FilterType::CHAIN_STEP; }

  void from_xml(pugi::xml_node node) override;

  void get_all_bins(const Particle& p, TallyEstimator estimator,
    FilterMatch& match) const override;

  void to_statepoint(hid_t filter_group) const override;

  std::string text_label(int bin) const override;

  //----------------------------------------------------------------------------
  // Accessors

  const vector<int>& bins() const { return bins_; }
  void set_bins(span<const int> bins);

protected:
  //----------------------------------------------------------------------------
  // Data members

  //! User-specified chain-step indices (e.g., {1, 2} for chains of depth 2).
  //! Stored as integers; sentinel value -1 (the ParticleData::chain_step_
  //! default) is reserved for "unset" and MUST NOT be supplied by users.
  vector<int> bins_;

  //! chain_step value -> bin_index lookup populated by `set_bins`.
  std::unordered_map<int, int> map_;
};

} // namespace openmc

#endif // OPENMC_D1SF_METHOD_D
#endif // OPENMC_TALLIES_FILTER_CHAIN_STEP_H
