//! \file method_f_banking.h
//! \brief D1S-F Method F — fission-coupled decay-photon
//!        banking helper + (α, r, K, L, E_b) metadata inheritance helpers.
//!
//! Developer: Sunghwan Yun
//! Institution: KAERI
//!
//! Implements the source-generation step (Case A
//! photon emission at fission events) as a parallel sibling to Method
//! D's xs-load-time chain synthesis (src/reaction.cpp:L75-164) +
//! runtime decay-photon banking (src/physics.cpp:L1169-1232). Method D
//! handles **activation** (neutron capture → decay photons); Method F
//! handles **fission** (neutron fission → fission products → decay
//! photons). The two physics classes coexist; the hooks declared here
//! never modify nor compile inside ``#ifdef OPENMC_D1SF_METHOD_D``
//! blocks (Method-D non-regression strategy: no Method F code inside a
//! Method D ``#ifdef`` block).
//!
//! ENTIRE file body is guarded by ``#ifdef OPENMC_D1SF_METHOD_F`` so
//! that with the flag OFF, the preprocessor output is byte-identical
//! to the D1SF-OFF baseline (and to the Method D build). Preserves
//! the D1SF-OFF and Method D build digests.
//!
//! Lower-bracketing-bin E_b convention: to resolve the energy-bin
//! ambiguity, the incident neutron energy is mapped to the
//! **lower bracketing bin** index in the precompute's broadcast ``energy_grid_eV``;
//! out-of-range energies clamp to the endpoint (= the yield-interpolation /
//! precompute grid-edge convention). NO continuous-energy interpolation at
//! the banking site; all interpolation is folded into the precomputed
//! ``a_{KL}^α(E_b; t_c) / ā_{KL}^α(E_b)`` factors at precompute time.
//!
//! 한국어
//! ------
//! D1S-F Method F 핵분열-결합 붕괴광자 banking 헬퍼.
//! 광원 생성 단계 (Case A 광자생성) 의 C++ 런타임 구현. Method D
//! (활성화) 와 평행 형제 (sibling) 관계로 공존하며 Method D 영역의
//! 바이트는 절대 변경하지 않는다 (Method D 비회귀 전략).
//!
//! 본 헤더 전체는 ``#ifdef OPENMC_D1SF_METHOD_F`` 로 보호되어,
//! 플래그 OFF 시 D1SF-OFF / Method D 빌드 산출물은 비트단위로 동일.

#ifndef OPENMC_METHOD_F_BANKING_H
#define OPENMC_METHOD_F_BANKING_H

#ifdef OPENMC_D1SF_METHOD_F

#include <cstddef>
#include <cstdint>
#include <vector>

#include "openmc/capi.h" // for openmc C-API error codes (re-export of stdint)
#include "openmc/particle.h"
#include "openmc/particle_data.h"

namespace openmc {
class Reaction;
namespace method_f {

//! \brief Convert an OpenMC GNDS-style nuclide name (e.g. "U235",
//!        "Am242_m1") to a ZAI integer ``Z*10000 + A*10 + m``.
//!
//! Matches the encoding used by the PrecomputeTable keys
//! ``factors[(α_zai, K_zai, L_idx, E_b_idx)]``. The two-character
//! element symbol (or one-character for H..Y boundary) is parsed via
//! a hard-coded periodic-table lookup; the A and metastable suffix
//! follow OpenMC's existing ``Nuclide::name_`` convention.
//!
//! Returns -1 on failure (unknown element symbol, malformed A, etc.).
//! Failure SHOULD never happen because all nuclide names come from
//! ``data::nuclides``, which was validated at xs-load time, but the
//! defensive sentinel preserves the ``-1`` sentinel convention.
//!
//! 한국어: OpenMC GNDS 이름 문자열을 ZAI 정수로 변환.
int nuclide_name_to_zai(const char* name);

//! \brief Find the index of the lower bracketing bin in the
//!        precompute table's incident-energy grid.
//!
//! Lower-bracketing-bin convention:
//! for ``E_grid = [E_0, E_1, ..., E_{N-1}]`` (ascending) and incident
//! ``E``, returns
//! - ``0``                 if ``E <= E_0``     (left clamp)
//! - ``N-1``               if ``E >= E_{N-1}`` (right clamp)
//! - ``i`` such that ``E_i <= E < E_{i+1}`` otherwise.
//!
//! Out-of-range clamps match the yield-interpolation / precompute grid-edge convention.
//! Implementation uses ``std::upper_bound`` (O(log N)). Empty grid
//! (``N == 0``) returns ``-1`` (sentinel; banking site must skip).
//!
//! 한국어: 입사 에너지의 하위 격자 빈 index 검색.
int find_lower_bracket_bin(double E_neutron, const double* grid_eV, std::size_t n_grid);

//! \brief Inherit Method F five-axis metadata from a parent
//!        ``ParticleData`` onto the most recently banked
//!        SourceSite entry (= ``secondary_bank().back()``).
//!
//! Invoked at every photon-emitting ``create_secondary`` site (Compton
//! electron, photoelectric electron, pair electron / positron, pair
//! annihilation photons, fluorescence photons / auger electrons,
//! bremsstrahlung photons) so that descendants of a Method F-tagged photon
//! carry the same (α, r, K, L, E_b) tuple into the FissionParentFilter
//! bin-attribution at the daughter's tally hit. Mirrors the existing
//! ``parent_nuclide_`` propagation pattern at
//! ``src/physics.cpp:L1221`` (Method D's `sample_secondary_photons`).
//!
//! \param p       parent particle carrying the (α, r, K, L, E_b) tuple.
//! \param created the value RETURNED by the ``create_secondary(...)``
//!                call this invocation pairs with. The function is a
//!                no-op when it is ``false``.
//!
//! This function does NOT delegate its pre-condition to the caller.
//! ``Particle::create_secondary`` (src/particle.cpp) returns ``false``
//! WITHOUT pushing anything when the secondary's energy is below
//! ``settings::energy_cutoff`` for its particle type, and the secondary
//! bank is LIFO. Tagging ``secondary_bank().back()`` after a failed
//! create_secondary would therefore stamp the five tags onto an unrelated,
//! previously banked particle — mis-attributing it to a fission parent
//! it never descended from, and (in a simultaneous Method D + Method F
//! build) producing a site that scores in both ChainStepFilter and
//! FissionParentFilter. Fluorescence is the realistic trigger: a shell
//! binding energy routinely falls below the default 1 keV photon cutoff
//! (src/photon.cpp ``atomic_relaxation``). Passing ``created`` makes the
//! guard mandatory at every call site — the parameter has deliberately
//! NO default argument, so any site that forgets it fails to compile.
//!
//! Independently, if the parent's tuple contains any ``-1`` sentinel the
//! call is a no-op (= "not Method-F-tagged → don't propagate",
//! consistent with ``filter_fission_parent.cpp`` sentinel discipline),
//! and an empty ``secondary_bank()`` is likewise tolerated.
//!
//! Attribution-only: this helper never creates, removes, re-weights,
//! re-energises or re-directs a banked particle. It writes exactly the
//! five Method F metadata ints on an entry that ``create_secondary``
//! already produced.
//!
//! 한국어: 부모 입자의 다섯 축 metadata 를 가장 최근 banking 된
//! SourceSite 에 상속. ``created`` 는 짝이 되는 ``create_secondary``
//! 의 반환값이며 ``false`` 이면 아무 것도 하지 않는다 (기본값 없음 —
//! 누락 시 컴파일 에러).
void inherit_to_last_bank(Particle& p, bool created);

//! \brief Bank decay photons at a fission collision site (Site A).
//!
//! Implements the source-generation pseudocode for Case A
//! (host nuclide already chosen by OpenMC's collision sampler at
//! src/physics.cpp::sample_neutron_reaction L96 ``sample_nuclide``):
//!
//! 1. Resolve α = ZAI of the fissioning parent (= ``i_nuclide``).
//! 2. Resolve E_b_idx = lower-bracketing bin in precompute energy grid.
//! 3. Compute branch correction ``C = sigma_f / sigma_t`` of the selected
//!    nuclide and ``w_n_eff = w_n * C``. The caller (sample_neutron_reaction)
//!    reaches this function at every collision with a fissionable nuclide
//!    whose fission cross section is positive, without sampling whether the
//!    neutron fissions, so C carries the fission probability of the
//!    collision. Survival biasing and weight windows do not change C. With a
//!    schema-1 (unified) table installed, the call goes to
//!    bank_unified_collision, whose weight w_n * kappa / q * envelope has
//!    kappa = sigma_f / sigma_t and q = 1: the same factor.
//! 4. Sample (K, L) ~ p_{KL|α}(E_b_idx) by inverting
//!    PrecomputeTable.sampling_cdf via std::upper_bound.
//! 5. E_γ = PrecomputeTable.lines[K][L][0] (deterministic line energy).
//! 6. Isotropic direction sample.
//! 7. Compute base weight w = w_n_eff * Ā^α(E_b_idx) (w_n_eff = w_n·C,
//!    C = sigma_f / sigma_t).
//! 8. Bank into ``p.secondary_bank()`` with the five-axis metadata
//!    populated on the SourceSite.
//!
//! Pre-condition: ``i_nuclide`` MUST identify a nuclide whose ZAI is a
//! key in the broadcast precompute; the precompute MUST be installed
//! (via ``openmc_method_f_set_precompute``) at simulation start.
//! Otherwise the function is a no-op (no abort; no banking) — this
//! permits Method F to be enabled in mixed materials where only some
//! nuclides are in the precompute scope. Diagnostic counters (number
//! of skipped fissions) are NOT currently surfaced (left to the diagnostics module).
//!
//! 한국어: 핵분열 충돌 site (Site A) 에서 붕괴광자 banking.
//! 광원 생성 의사코드의 8 단계 (α / E_b / C / (K,L) 표본 / E_γ / 방향 /
//! 가중치 / banking) 를 그대로 구현.
void bank_decay_photons(Particle& p, int i_nuclide);

//! Microscopic reaction cross section [barn]. / 반응 단면적.
struct ReactionRate {
  int mt;
  double sigma;
};

//! Installed-table collision producer; shared by both real hooks.
//! 설치된 표의 충돌 광자 생성. False only when no unified table is installed.
//! sigma_total [barn]; rates contain distinct represented physical MTs.
bool bank_unified_collision(Particle& p, int i_nuclide, int alpha_zai,
  double sigma_total, const std::vector<ReactionRate>& rates);

//! Activation hook, before legacy RNG/state changes. / 활성화 충돌 경로.
bool bank_activation_decay_photons(Particle& p, int i_nuclide);

//! Cache-to-bank production route, shared by the nuclide hook and fixtures.
//! 실제 반응 객체와 충돌 캐시를 사용하는 활성화 경로. Cross sections [barn].
bool bank_activation_decay_photons(Particle& p, int i_nuclide, int alpha_zai,
  const NuclideMicroXS& micro, const std::vector<const Reaction*>& reactions);

//! Table readiness and scope diagnostics. / 표 준비 상태 및 범위 진단.
bool unified_precompute_installed();
std::uint64_t unified_unsupported_collisions();

//! Release all Method F session tables and diagnostics after transport stops.
//! Full openmc_finalize is the lifetime boundary for legacy and unified modes;
//! openmc_simulation_finalize deliberately does not clear these tables.
void clear_method_f_precompute();

} // namespace method_f
} // namespace openmc

//! \brief C-API entry: install the precomputed Method F table at
//!        simulation start. Called once per MPI rank from the Python
//!        wrapper ``openmc.deplete.d1s.install_method_f_precompute_table``.
//!
//! Layout (all arrays C-contiguous; ownership stays with the caller —
//! data is COPIED into module-scope storage at install time):
//!
//! * ``n_factors`` — count of (α, K, L, E_b) factor entries
//! * ``factors_keys`` — 4*n_factors ints grouped (α_zai, K_zai, L_idx,
//!   E_b_idx) per entry
//! * ``factors_values`` — flat n_factors*n_cooling doubles row-major:
//!   ``factors_values[i*n_cooling + j] = a/ā at cooling time j``
//! * ``n_cooling`` — len(cooling_times_s)
//! * ``n_a_bar`` — count of A_bar entries (= count of (α, E_b) pairs
//!   that have any support; same count for sampling_cdf and
//!   support_index)
//! * ``a_bar_keys`` — 2*n_a_bar ints grouped (α_zai, E_b_idx)
//! * ``a_bar_values`` — n_a_bar doubles
//! * ``n_cdf_total`` — sum over all (α, E_b) of len(sampling_cdf[α, E_b])
//! * ``cdf_offsets`` — n_a_bar+1 ints; CSR-style start indices into
//!   cdf_values / support_keys
//! * ``cdf_values`` — n_cdf_total doubles
//! * ``support_keys`` — 2*n_cdf_total ints grouped (K_zai, L_idx)
//! * ``n_lines`` — count of line-energy entries
//! * ``lines_keys`` — 2*n_lines ints grouped (K_zai, L_idx)
//! * ``lines_values`` — n_lines doubles in eV
//! * ``n_grid`` — len(energy_grid_eV)
//! * ``grid_eV`` — n_grid doubles, ascending
//!
//! Returns 0 on success; an OPENMC_E_* error code on failure.
//!
//! 한국어: 사전계산 테이블을 C++ 런타임에 설치하는 단일 C-API.
#ifdef __cplusplus
extern "C" {
#endif

int openmc_method_f_set_precompute(
  int n_factors,
  const int* factors_keys,
  const double* factors_values,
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
  const double* grid_eV);

//! Version 1: factor/group/line key strides 5/3/2. / 버전 1 키 간격.
int openmc_unified_set_precompute_v1(
  int n_factors, const int* factors_keys, const double* factors_values,
  int n_cooling, int n_a_bar, const int* a_bar_keys,
  const double* a_bar_values, int n_cdf_total, const int* cdf_offsets,
  const double* cdf_values, const int* support_keys, int n_lines,
  const int* lines_keys, const double* lines_values,
  int n_grid, const double* grid_eV);

#ifdef __cplusplus
}
#endif

#endif // OPENMC_D1SF_METHOD_F
#endif // OPENMC_METHOD_F_BANKING_H
