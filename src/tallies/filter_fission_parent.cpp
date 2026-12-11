// Developer: Sunghwan Yun
// Institution: KAERI

#include "openmc/tallies/filter_fission_parent.h"

#ifdef OPENMC_D1SF_METHOD_F

#include <cstdint> // for int64_t

#include <fmt/core.h>

#include "openmc/capi.h"
#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/xml_interface.h"

namespace openmc {

// Five-axis attribution and per-bin correction contract.
// 다섯 축 식별자와 버전 표지를 함께 직렬화한다.
void FissionParentFilter::from_xml(pugi::xml_node node)
{
  // Markers prevent an old 20-int payload being read as four five-axis keys.
  if (!check_for_node(node, "schema_version") ||
      !check_for_node(node, "key_arity") ||
      get_node_value(node, "schema_version") != "1" ||
      get_node_value(node, "key_arity") != "5") {
    fatal_error("FissionParentFilter requires schema_version=1 and key_arity=5; "
                "legacy four-axis XML must be regenerated explicitly.");
  }
  auto raw = get_node_array<int>(node, "bins");
  if (raw.size() % UNIFIED_FILTER_KEY_ARITY != 0) {
    fatal_error("FissionParentFilter schema v1 bins length must be a multiple of 5.");
  }
  vector<FissionParentTuple> tuples;
  tuples.reserve(raw.size() / UNIFIED_FILTER_KEY_ARITY);
  for (std::size_t i = 0; i < raw.size(); i += UNIFIED_FILTER_KEY_ARITY) {
    if (raw[i] <= 0 || raw[i + 1] <= 0 || raw[i + 2] <= 0 ||
        raw[i + 3] < 0 || raw[i + 4] < 0 ||
        (raw[i + 1] != N_FISSION && raw[i + 4] != 0)) {
      fatal_error("FissionParentFilter invalid five-axis key: positive ZAI/MT, "
                  "nonnegative indices and activation incident bin 0 required.");
    }
    tuples.emplace_back(raw[i], raw[i + 1], raw[i + 2], raw[i + 3], raw[i + 4]);
  }
  this->set_bins(tuples);
}

void FissionParentFilter::set_bins(span<const FissionParentTuple> bins)
{
  // Clear existing storage
  bins_.clear();
  bins_.reserve(bins.size());
  map_.clear();

  // Populate bins_ (ordered: index -> tuple) and map_ (tuple -> index).
  // Duplicate tuples: the later entry overwrites the earlier index in map_
  // — matches ChainStepFilter::set_bins behaviour (last-wins).
  for (int64_t i = 0; i < bins.size(); ++i) {
    bins_.push_back(bins[i]);
    map_[bins[i]] = static_cast<int>(i);
  }

  n_bins_ = bins_.size();
}

void FissionParentFilter::get_all_bins(
  const Particle& p, TallyEstimator estimator, FilterMatch& match) const
{
  // Suppress unused-parameter warning — bin attribution is independent of
  // the tally estimator class for this filter (analogous to ChainStepFilter).
  (void)estimator;

  // All five inherited tags are required; 다섯 태그 모두 필요.
  int alpha = p.fission_parent_alpha();
  int r = p.reaction_mt();
  int K = p.fission_product_K();
  int L = p.fission_line_L();
  int E_b = p.incident_energy_bin();
  if (alpha < 0 || r < 0 || K < 0 || L < 0 || E_b < 0)
    return;

  FissionParentTuple key {alpha, r, K, L, E_b};
  auto it = map_.find(key);
  if (it != map_.end()) {
    match.bins_.push_back(it->second);
    match.weights_.push_back(1.0);
  }
}

void FissionParentFilter::to_statepoint(hid_t filter_group) const
{
  // Base class writes type_str + n_bins.
  Filter::to_statepoint(filter_group);

  // Versioned five-axis flat layout; 버전이 없는 구형 자료와 구별한다.
  write_dataset(filter_group, "schema_version", UNIFIED_FILTER_SCHEMA_VERSION);
  write_dataset(filter_group, "key_arity", UNIFIED_FILTER_KEY_ARITY);
  vector<int> flat;
  flat.reserve(UNIFIED_FILTER_KEY_ARITY * bins_.size());
  for (const auto& t : bins_) {
    flat.push_back(std::get<0>(t));
    flat.push_back(std::get<1>(t));
    flat.push_back(std::get<2>(t));
    flat.push_back(std::get<3>(t));
    flat.push_back(std::get<4>(t));
  }
  write_dataset(filter_group, "bins", flat);
}

std::string FissionParentFilter::text_label(int bin) const
{
  // Bin index out of range is a programming bug (n_bins_ tracks bins_.size())
  // — caller is responsible for passing a valid index. We avoid a fatal
  // here to match Method D's text_label leniency (also unchecked at
  // bins_[bin]).
  const auto& t = bins_[bin];
  return fmt::format("Fission Parent alpha={} r={} K={} L={} E_b={}", std::get<0>(t),
    std::get<1>(t), std::get<2>(t), std::get<3>(t), std::get<4>(t));
}

} // namespace openmc

#endif // OPENMC_D1SF_METHOD_F
