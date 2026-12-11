// Developer: Sunghwan Yun
// Institution: KAERI

#include "openmc/tallies/filter_chain_step.h"

#ifdef OPENMC_D1SF_METHOD_D

#include <cstdint> // for int64_t

#include <fmt/core.h>

#include "openmc/capi.h"
#include "openmc/xml_interface.h"

namespace openmc {

//==============================================================================
// ChainStepFilter implementation
//
// Method D filter binning particles by their chain-step integer metadata
// (carried by `ParticleData::chain_step_`, propagated through the existing
// secondary-bank inheritance hook in `particle.cpp` under
// `#ifdef OPENMC_D1SF_METHOD_D`). Architectural mirror of
// `ParentNuclideFilter` (filter_parent_nuclide.cpp), but bins are plain
// integers — no `data::chain_nuclide_map` lookup needed.
//==============================================================================

void ChainStepFilter::from_xml(pugi::xml_node node)
{
  // Bins are integer chain-step indices; parse directly with no name->index
  // translation step (unlike ParentNuclideFilter which translates nuclide
  // names through `data::chain_nuclide_map`).
  auto bins = get_node_array<int>(node, "bins");
  this->set_bins(bins);
}

void ChainStepFilter::set_bins(span<const int> bins)
{
  // Clear existing bins
  bins_.clear();
  bins_.reserve(bins.size());
  map_.clear();

  // Populate bins_ and map_ (chain_step value -> bin_index). If the user
  // supplies duplicate bin values, the later entry overwrites the earlier
  // one's map entry; this matches `ParentNuclideFilter::set_bins` behavior.
  for (int64_t i = 0; i < bins.size(); ++i) {
    bins_.push_back(bins[i]);
    map_[bins[i]] = i;
  }

  n_bins_ = bins_.size();
}

void ChainStepFilter::get_all_bins(
  const Particle& p, TallyEstimator estimator, FilterMatch& match) const
{
  // Get the particle's chain-step index. Default value -1 (the ParticleData
  // brace-initialized sentinel) indicates "Method D metadata not set" and
  // will not match any user-specified bin, scoring nothing — matching
  // ParentNuclideFilter's default-mismatch semantics for non-D1S photons.
  int chain_step = p.chain_step();

  // Find bin matching chain_step
  auto search = map_.find(chain_step);
  if (search != map_.end()) {
    match.bins_.push_back(search->second);
    match.weights_.push_back(1.0);
  }
}

void ChainStepFilter::to_statepoint(hid_t filter_group) const
{
  Filter::to_statepoint(filter_group);
  // Bins are integers (chain-step indices), not nuclide names. Statepoint
  // HDF5 round-trip on the Python side reads these as ints directly.
  write_dataset(filter_group, "bins", bins_);
}

std::string ChainStepFilter::text_label(int bin) const
{
  return fmt::format("Chain Step {}", bins_[bin]);
}

} // namespace openmc

#endif // OPENMC_D1SF_METHOD_D
