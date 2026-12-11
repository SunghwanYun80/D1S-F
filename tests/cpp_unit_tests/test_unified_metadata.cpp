// Metadata producer routes; 실제 생성 경로의 식별자 보존.
// Frozen before execution: exact integer/bin/weight equality, no tolerance,
// no sampling. MPI ring uses two unequal sites and the configured rank count.
//
// Developer: Sunghwan Yun
// Institution: KAERI
#include <array>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "openmc/geometry.h"
#include "openmc/initialize.h"
#include "openmc/message_passing.h"
#include "openmc/particle.h"
#include "openmc/settings.h"

#if defined(OPENMC_D1SF_METHOD_D) || defined(OPENMC_D1SF_METHOD_F)
extern "C" int openmc_d1sf_source_site_layout_v1(int*, int*, int*);
#endif

#ifdef OPENMC_D1SF_METHOD_F
#include "openmc/hdf5_interface.h"
#include "openmc/method_f_banking.h"
#include "openmc/tallies/filter_fission_parent.h"
#if defined(__unix__)
#include <sys/wait.h>
#include <unistd.h>
#endif
#endif

using namespace openmc;

namespace {
// Preserve global settings on assertion failure; 전역 설정 복원.
struct ContinuousEnergy {
  bool old {settings::run_CE};
  int old_coordinate_levels {model::n_coord_levels};
  ContinuousEnergy()
  {
    settings::run_CE = true;
    // from_source accesses coordinate zero; 생성 전에 좌표 저장 공간 확보.
    model::n_coord_levels = 1;
  }
  ~ContinuousEnergy()
  {
    model::n_coord_levels = old_coordinate_levels;
    settings::run_CE = old;
  }
};

SourceSite make_site(int mt = 18)
{
  SourceSite site {};
  site.particle = ParticleType::photon;
  site.r = {1.0, 2.0, 3.0};
  site.u = {0.0, 0.0, 1.0};
  site.E = 1.0e6; // [eV]
  site.wgt = 2.0;
  site.time = 0.25; // [s]
  site.parent_nuclide = 7;
#ifdef OPENMC_D1SF_METHOD_D
  site.chain_step = 3;
#endif
#ifdef OPENMC_D1SF_METHOD_F
  site.fission_parent_alpha = 922350;
  site.reaction_mt = mt;
  site.fission_product_K = 551370;
  site.fission_line_L = 2;
  site.incident_energy_bin = 0;
#else
  (void)mt;
#endif
  return site;
}
}

TEST_CASE("Unified metadata: source restoration in each macro variant")
{
  ContinuousEnergy scope;
  auto site = make_site();
  Particle p;
  p.from_source(&site);
  REQUIRE(p.E() == site.E);
  REQUIRE(p.wgt() == site.wgt);
  REQUIRE(p.parent_nuclide() == 7);
#ifdef OPENMC_D1SF_METHOD_D
  REQUIRE(p.chain_step() == 3);
#endif
#ifdef OPENMC_D1SF_METHOD_F
  REQUIRE(p.reaction_mt() == 18);
  site.reaction_mt = -1;
  p.from_source(&site);
  REQUIRE(p.reaction_mt() == -1);
#endif
}

#if defined(OPENMC_D1SF_METHOD_D) || defined(OPENMC_D1SF_METHOD_F)
TEST_CASE("Unified metadata: ctypes layout query describes compiled SourceSite")
{
  int d = -1, f = -1, size = -1;
  REQUIRE(openmc_d1sf_source_site_layout_v1(&d, &f, &size) == 0);
  REQUIRE(size == sizeof(SourceSite));
#ifdef OPENMC_D1SF_METHOD_D
  REQUIRE(d == 1);
#else
  REQUIRE(d == 0);
#endif
#ifdef OPENMC_D1SF_METHOD_F
  REQUIRE(f == 1);
  REQUIRE(offsetof(SourceSite, reaction_mt) ==
    offsetof(SourceSite, fission_parent_alpha) + sizeof(int));
  REQUIRE(offsetof(SourceSite, fission_product_K) ==
    offsetof(SourceSite, reaction_mt) + sizeof(int));
#else
  REQUIRE(f == 0);
#endif
  REQUIRE(openmc_d1sf_source_site_layout_v1(nullptr, &f, &size) != 0);
  REQUIRE(openmc_d1sf_source_site_layout_v1(&d, nullptr, &size) != 0);
  REQUIRE(openmc_d1sf_source_site_layout_v1(&d, &f, nullptr) != 0);
}
#endif

#ifdef OPENMC_D1SF_METHOD_F
TEST_CASE("Unified metadata: bank descendants and split retain reaction bins")
{
  ContinuousEnergy scope;
  FissionParentFilter filter;
  std::vector<FissionParentTuple> bins {
    {922350, 18, 551370, 2, 0}, {922350, 102, 551370, 2, 0}};
  filter.set_bins({bins.data(), bins.size()});
  for (int mt : {18, 102}) {
    auto site = make_site(mt);
    Particle p;
    p.from_source(&site);
    p.seeds(0) = 918273;
    for (auto type : {ParticleType::photon, ParticleType::electron,
           ParticleType::positron}) {
      const double energy = settings::energy_cutoff[static_cast<int>(type)] + 1.e6;
      bool created = p.create_secondary(0.5, {0., 0., 1.}, energy, type);
      REQUIRE(created);
      method_f::inherit_to_last_bank(p, created);
      Particle daughter;
      daughter.from_source(&p.secondary_bank().back());
      FilterMatch match;
      filter.get_all_bins(daughter, TallyEstimator::ANALOG, match);
      REQUIRE(match.bins_.size() == 1);
      REQUIRE(match.bins_[0] == (mt == 18 ? 0 : 1));
      REQUIRE(match.weights_[0] == 1.0);
      REQUIRE(daughter.wgt() == 0.5);
      // Rejection must leave the previous bank entry unchanged.
      const auto count = p.secondary_bank().size();
      p.reaction_mt() = 777;
      created = p.create_secondary(0.5, {0., 0., 1.},
        settings::energy_cutoff[static_cast<int>(type)] - 1.0, type);
      REQUIRE_FALSE(created);
      method_f::inherit_to_last_bank(p, created);
      REQUIRE(p.secondary_bank().size() == count);
      REQUIRE(p.secondary_bank().back().reaction_mt == mt);
      p.reaction_mt() = mt;
    }
    p.split(0.25);
    Particle split;
    split.from_source(&p.secondary_bank().back());
    FilterMatch match;
    filter.get_all_bins(split, TallyEstimator::TRACKLENGTH, match);
    REQUIRE(match.bins_.size() == 1);
    REQUIRE(match.bins_[0] == (mt == 18 ? 0 : 1));
    REQUIRE(split.wgt() == 0.25);
    REQUIRE(p.seeds(0) == 918273);
  }
}

TEST_CASE("Unified metadata: each absent axis blocks propagation and attribution")
{
  ContinuousEnergy scope;
  FissionParentFilter filter;
  std::vector<FissionParentTuple> bins {{922350, 18, 551370, 2, 0}};
  filter.set_bins({bins.data(), bins.size()});
  for (int axis = 0; axis < 5; ++axis) {
    auto site = make_site();
    std::array<int*, 5> fields {&site.fission_parent_alpha, &site.reaction_mt,
      &site.fission_product_K, &site.fission_line_L, &site.incident_energy_bin};
    *fields[axis] = -1;
    Particle p;
    p.from_source(&site);
    FilterMatch match;
    filter.get_all_bins(p, TallyEstimator::ANALOG, match);
    REQUIRE(match.bins_.empty());
    bool created = p.create_secondary(1., {0., 0., 1.}, 1.e9, ParticleType::photon);
    REQUIRE(created);
    method_f::inherit_to_last_bank(p, created);
    REQUIRE(p.secondary_bank().back().reaction_mt == -1);
  }
}

TEST_CASE("Unified metadata: XML and statepoint carry explicit schema")
{
  pugi::xml_document doc;
  REQUIRE(doc.load_string("<filter><schema_version>1</schema_version>"
    "<key_arity>5</key_arity><bins>922350 18 551370 2 0 "
    "922350 102 551370 2 0</bins></filter>"));
  FissionParentFilter filter;
  filter.from_xml(doc.child("filter"));
  REQUIRE(filter.bins().size() == 2);
  REQUIRE(std::get<1>(filter.bins()[1]) == 102);
  // In-memory HDF5: no shared filesystem fixture or rank filename race.
  hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
  REQUIRE(H5Pset_fapl_core(fapl, 4096, false) >= 0);
  hid_t file = H5Fcreate("unified_metadata.h5", H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
  REQUIRE(file >= 0);
  H5Pclose(fapl);
  filter.to_statepoint(file);
  int schema = 0, arity = 0;
  read_dataset(file, "schema_version", schema);
  read_dataset(file, "key_arity", arity);
  vector<int> flat;
  read_dataset(file, "bins", flat);
  REQUIRE(schema == 1);
  REQUIRE(arity == 5);
  REQUIRE(flat == vector<int> {922350, 18, 551370, 2, 0, 922350, 102, 551370, 2, 0});
  H5Fclose(file);
}

#if defined(__unix__)
TEST_CASE("Unified metadata: actual XML parser rejects stale and malformed payloads")
{
  // Run before MPI initialization (MPI test is separately selected [mpi]).
  // Fatal parser diagnostics are checked as well as the child's exit status.
  const std::vector<std::pair<std::string, std::string>> cases {
    {"<bins>922350 551370 2 0</bins>", "requires schema_version=1"},
    {"<bins>1 2 3 4 1 2 3 4 1 2 3 4 1 2 3 4 1 2 3 4</bins>", "requires schema_version=1"},
    {"<schema_version>2</schema_version><key_arity>5</key_arity><bins/>", "requires schema_version=1"},
    {"<schema_version>1</schema_version><key_arity>4</key_arity><bins/>", "requires schema_version=1"},
    {"<schema_version>1</schema_version><key_arity>5</key_arity><bins>1 2 3 4</bins>", "multiple of 5"},
    {"<schema_version>1</schema_version><key_arity>5</key_arity><bins>922350 102 551370 2 1</bins>", "invalid five-axis key"}};
  for (const auto& item : cases) {
    int output[2];
    REQUIRE(pipe(output) == 0);
    pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
      close(output[0]);
      dup2(output[1], STDERR_FILENO);
      close(output[1]);
      pugi::xml_document doc;
      doc.load_string(("<filter>" + item.first + "</filter>").c_str());
      FissionParentFilter filter;
      filter.from_xml(doc.child("filter"));
      _exit(0);
    }
    close(output[1]);
    std::string diagnostic;
    std::array<char, 1024> buffer;
    ssize_t count;
    while ((count = read(output[0], buffer.data(), buffer.size())) > 0)
      diagnostic.append(buffer.data(), static_cast<std::size_t>(count));
    close(output[0]);
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) != 0);
    REQUIRE(diagnostic.find(item.second) != std::string::npos);
  }
}
#endif
#endif

#ifdef OPENMC_MPI
TEST_CASE("Unified metadata: registered MPI type preserves two-site ring", "[.][mpi]")
{
  initialize_mpi(MPI_COMM_WORLD);
  std::array<SourceSite, 2> sent {make_site(18), make_site(102)};
  std::array<SourceSite, 2> received {};
  for (int i = 0; i < 2; ++i) {
    sent[i].parent_id = 100 * mpi::rank + i;
    sent[i].progeny_id = 500 * mpi::rank + i;
  }
  const int next = (mpi::rank + 1) % mpi::n_procs;
  const int previous = (mpi::rank + mpi::n_procs - 1) % mpi::n_procs;
  MPI_Sendrecv(sent.data(), 2, mpi::source_site, next, 1,
    received.data(), 2, mpi::source_site, previous, 1,
    mpi::intracomm, MPI_STATUS_IGNORE);
  for (int i = 0; i < 2; ++i) {
    REQUIRE(received[i].parent_id == 100 * previous + i);
    REQUIRE(received[i].progeny_id == 500 * previous + i);
    REQUIRE(received[i].E == sent[i].E);
    REQUIRE(received[i].parent_nuclide == sent[i].parent_nuclide);
#ifdef OPENMC_D1SF_METHOD_D
    REQUIRE(received[i].chain_step == sent[i].chain_step);
#endif
#ifdef OPENMC_D1SF_METHOD_F
    REQUIRE(received[i].fission_parent_alpha == sent[i].fission_parent_alpha);
    REQUIRE(received[i].reaction_mt == sent[i].reaction_mt);
    REQUIRE(received[i].fission_product_K == sent[i].fission_product_K);
    REQUIRE(received[i].fission_line_L == sent[i].fission_line_L);
    REQUIRE(received[i].incident_energy_bin == sent[i].incident_energy_bin);
#endif
  }
  MPI_Type_free(&mpi::source_site);
  MPI_Type_free(&mpi::collision_track_site);
  MPI_Finalize();
}
#endif
