#include "openmc/initialize.h"

#include <clocale>
#include <cstddef>
#include <cstdlib> // for getenv
#include <cstring>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif
#include <fmt/core.h>

#include "openmc/capi.h"
#include "openmc/chain.h"
#include "openmc/constants.h"
#include "openmc/cross_sections.h"
#include "openmc/error.h"
#include "openmc/file_utils.h"
#include "openmc/geometry_aux.h"
#include "openmc/hdf5_interface.h"
#include "openmc/material.h"
#include "openmc/memory.h"
#include "openmc/message_passing.h"
#include "openmc/mgxs_interface.h"
#include "openmc/nuclide.h"
#include "openmc/openmp_interface.h"
#include "openmc/output.h"
#include "openmc/plot.h"
#include "openmc/random_lcg.h"
#include "openmc/settings.h"
#include "openmc/simulation.h"
#include "openmc/string_utils.h"
#include "openmc/summary.h"
#include "openmc/tallies/tally.h"
#include "openmc/thermal.h"
#include "openmc/timer.h"
#include "openmc/vector.h"
#include "openmc/weight_windows.h"

#if defined(OPENMC_D1SF_METHOD_D) || defined(OPENMC_D1SF_METHOD_F)
// Explicit in-memory ABI query for ctypes; ctypes 메모리 배치 조회.
// The base/OFF binary has no new symbol or structure fields.
extern "C" int openmc_d1sf_source_site_layout_v1(
  int* method_d, int* method_f, int* size)
{
  if (!method_d || !method_f || !size)
    return OPENMC_E_INVALID_ARGUMENT;
#ifdef OPENMC_D1SF_METHOD_D
  *method_d = 1;
#else
  *method_d = 0;
#endif
#ifdef OPENMC_D1SF_METHOD_F
  *method_f = 1;
#else
  *method_f = 0;
#endif
  *size = static_cast<int>(sizeof(openmc::SourceSite));
  return 0;
}
#endif

#ifdef OPENMC_LIBMESH_ENABLED
#include "libmesh/libmesh.h"
#endif

int openmc_init(int argc, char* argv[], const void* intracomm)
{
  using namespace openmc;

#ifdef OPENMC_MPI
  // Check if intracomm was passed
  MPI_Comm comm;
  if (intracomm) {
    comm = *static_cast<const MPI_Comm*>(intracomm);
  } else {
    comm = MPI_COMM_WORLD;
  }

  // Initialize MPI for C++
  initialize_mpi(comm);
#endif

  // Parse command-line arguments
  int err = parse_command_line(argc, argv);
  if (err)
    return err;

#ifdef OPENMC_LIBMESH_ENABLED
  const int n_threads = num_threads();
  // initialize libMesh if it hasn't been initialized already
  // (if initialized externally, the libmesh_init object needs to be provided
  // also)
  if (!settings::libmesh_init && !libMesh::initialized()) {
#ifdef OPENMC_MPI
    // pass command line args, empty MPI communicator, and number of threads.
    // Because libMesh was not initialized, we assume that OpenMC is the primary
    // application and that its main MPI comm should be used.
    settings::libmesh_init =
      make_unique<libMesh::LibMeshInit>(argc, argv, comm, n_threads);
#else
    // pass command line args, empty MPI communicator, and number of threads
    settings::libmesh_init =
      make_unique<libMesh::LibMeshInit>(argc, argv, 0, n_threads);
#endif

    settings::libmesh_comm = &(settings::libmesh_init->comm());
  }

#endif

  // Start total and initialization timer
  simulation::time_total.start();
  simulation::time_initialize.start();

#ifdef _OPENMP
  // If OMP_SCHEDULE is not set, default to a static schedule
  char* envvar = std::getenv("OMP_SCHEDULE");
  if (!envvar) {
    omp_set_schedule(omp_sched_static, 0);
  }
#endif

  // Initialize random number generator -- if the user specifies a seed and/or
  // stride, it will be re-initialized later
  openmc::openmc_set_seed(DEFAULT_SEED);
  openmc::openmc_set_stride(DEFAULT_STRIDE);

  // Copy previous locale and set locale to C. This is a workaround for an issue
  // whereby when openmc_init is called from the plotter, the Qt application
  // framework first calls std::setlocale, which affects how pugixml reads
  // floating point numbers due to a bug:
  // https://github.com/zeux/pugixml/issues/469
  std::string prev_locale = std::setlocale(LC_ALL, nullptr);
  if (std::setlocale(LC_ALL, "C") == NULL) {
    fatal_error("Cannot set locale to C.");
  }

  // Read XML input files
  if (!read_model_xml())
    read_separate_xml_files();

  // Reset locale to previous state
  if (std::setlocale(LC_ALL, prev_locale.c_str()) == NULL) {
    fatal_error("Cannot reset locale.");
  }

  // Write some initial output under the header if needed
  initial_output();

  // Check for particle restart run
  if (settings::particle_restart_run)
    settings::run_mode = RunMode::PARTICLE;

  // Stop initialization timer
  simulation::time_initialize.stop();
  simulation::time_total.stop();

  return 0;
}

namespace openmc {

#ifdef OPENMC_MPI

#if defined(OPENMC_D1SF_METHOD_D) || defined(OPENMC_D1SF_METHOD_F)
// ---------------------------------------------------------------------------
// Compile-time SourceSite layout pin.
//
// The runtime checks in initialize_mpi() below are count-, size- and
// displacement-based. None of them can see a struct member that occupies
// space the compiler was going to waste on padding anyway. These assertions
// close every OTHER insertion point at compile time: each member must begin
// exactly where its predecessor ended, so adding, removing, reordering or
// re-typing any member breaks the build HERE, next to the MPI datatype that
// has to be updated in lockstep (the requirement stated at
// particle_data.h L36-42).
//
// They are written RELATIVELY (offsetof(next) == offsetof(prev) +
// sizeof(prev)) rather than against absolute byte constants, so they encode
// the layout invariant without hardcoding an ABI. SourceSite is
// standard-layout (all members public, no bases, no virtuals), so offsetof
// is well-defined. ``offsetof`` comes from <cstddef>, already included at
// the top of this file — no new system include.
//
// The ONE place a member can still hide is the alignment gap in front of the
// trailing int64_t pair; see the (2) PADDING-BOUND commentary in
// initialize_mpi() for the exact residual case and why it is not closed here.
// ---------------------------------------------------------------------------
static_assert(offsetof(SourceSite, r) == 0,
  "SourceSite layout changed: r is no longer the first member. Update the "
  "MPI datatype registration in initialize_mpi().");
static_assert(offsetof(SourceSite, u) ==
                offsetof(SourceSite, r) + sizeof(SourceSite::r),
  "SourceSite layout changed between r and u.");
static_assert(offsetof(SourceSite, E) ==
                offsetof(SourceSite, u) + sizeof(SourceSite::u),
  "SourceSite layout changed between u and E.");
static_assert(offsetof(SourceSite, time) ==
                offsetof(SourceSite, E) + sizeof(SourceSite::E),
  "SourceSite layout changed between E and time.");
static_assert(offsetof(SourceSite, wgt) ==
                offsetof(SourceSite, time) + sizeof(SourceSite::time),
  "SourceSite layout changed between time and wgt.");
static_assert(offsetof(SourceSite, delayed_group) ==
                offsetof(SourceSite, wgt) + sizeof(SourceSite::wgt),
  "SourceSite layout changed between wgt and delayed_group.");
static_assert(offsetof(SourceSite, surf_id) ==
                offsetof(SourceSite, delayed_group) +
                  sizeof(SourceSite::delayed_group),
  "SourceSite layout changed between delayed_group and surf_id.");
static_assert(offsetof(SourceSite, particle) ==
                offsetof(SourceSite, surf_id) + sizeof(SourceSite::surf_id),
  "SourceSite layout changed between surf_id and particle.");
static_assert(offsetof(SourceSite, parent_nuclide) ==
                offsetof(SourceSite, particle) + sizeof(SourceSite::particle),
  "SourceSite layout changed between particle and "
  "parent_nuclide.");
#ifdef OPENMC_D1SF_METHOD_D
static_assert(offsetof(SourceSite, chain_step) ==
                offsetof(SourceSite, parent_nuclide) +
                  sizeof(SourceSite::parent_nuclide),
  "SourceSite layout changed between parent_nuclide and chain_step "
  "(Method D).");
#endif
#ifdef OPENMC_D1SF_METHOD_F
#ifdef OPENMC_D1SF_METHOD_D
static_assert(offsetof(SourceSite, fission_parent_alpha) ==
                offsetof(SourceSite, chain_step) +
                  sizeof(SourceSite::chain_step),
  "SourceSite layout changed between chain_step and fission_parent_alpha "
  "(simultaneous Method D + Method F).");
#else
static_assert(offsetof(SourceSite, fission_parent_alpha) ==
                offsetof(SourceSite, parent_nuclide) +
                  sizeof(SourceSite::parent_nuclide),
  "SourceSite layout changed between parent_nuclide and "
  "fission_parent_alpha (Method F).");
#endif
static_assert(offsetof(SourceSite, reaction_mt) ==
                offsetof(SourceSite, fission_parent_alpha) +
                  sizeof(SourceSite::fission_parent_alpha),
  "SourceSite layout changed between alpha and reaction_mt.");
static_assert(offsetof(SourceSite, fission_product_K) ==
                offsetof(SourceSite, reaction_mt) + sizeof(SourceSite::reaction_mt),
  "SourceSite layout changed between reaction_mt and emitter.");
static_assert(offsetof(SourceSite, fission_line_L) ==
                offsetof(SourceSite, fission_product_K) +
                  sizeof(SourceSite::fission_product_K),
  "SourceSite layout changed between fission_product_K and "
  "fission_line_L.");
static_assert(offsetof(SourceSite, incident_energy_bin) ==
                offsetof(SourceSite, fission_line_L) +
                  sizeof(SourceSite::fission_line_L),
  "SourceSite layout changed between fission_line_L and "
  "incident_energy_bin.");
#endif

//! Byte just past the last int-typed SourceSite member, i.e. the start of
//! the only alignment gap this struct is permitted to contain.
constexpr size_t SOURCE_SITE_LAST_INT_END =
#if defined(OPENMC_D1SF_METHOD_F)
  offsetof(SourceSite, incident_energy_bin) +
  sizeof(SourceSite::incident_energy_bin);
#elif defined(OPENMC_D1SF_METHOD_D)
  offsetof(SourceSite, chain_step) + sizeof(SourceSite::chain_step);
#else
  offsetof(SourceSite, parent_nuclide) + sizeof(SourceSite::parent_nuclide);
#endif

static_assert(offsetof(SourceSite, parent_id) >= SOURCE_SITE_LAST_INT_END,
  "SourceSite layout changed: parent_id precedes the "
  "int block.");
static_assert(
  offsetof(SourceSite, parent_id) - SOURCE_SITE_LAST_INT_END <
    alignof(int64_t),
  "SourceSite has more padding in front of parent_id than int64_t alignment "
  "can explain — an unregistered member has been inserted "
  "there.");
static_assert(offsetof(SourceSite, progeny_id) ==
                offsetof(SourceSite, parent_id) +
                  sizeof(SourceSite::parent_id),
  "SourceSite layout changed between parent_id and "
  "progeny_id.");
static_assert(sizeof(SourceSite) == offsetof(SourceSite, progeny_id) +
                                      sizeof(SourceSite::progeny_id),
  "SourceSite has trailing bytes after progeny_id — a member was appended "
  "without updating the MPI datatype.");

#endif

void initialize_mpi(MPI_Comm intracomm)
{
  mpi::intracomm = intracomm;

  // Initialize MPI
  int flag;
  MPI_Initialized(&flag);
  if (!flag)
    MPI_Init(nullptr, nullptr);

  // Determine number of processes and rank for each
  MPI_Comm_size(intracomm, &mpi::n_procs);
  MPI_Comm_rank(intracomm, &mpi::rank);
  mpi::master = (mpi::rank == 0);

  // Create bank datatype
  SourceSite b;

#if defined(OPENMC_D1SF_METHOD_D) || defined(OPENMC_D1SF_METHOD_F)
  // ---------------------------------------------------------------------
  // SourceSite MPI datatype registration — D1S-F method-flag aware.
  //
  // Method D: extend SourceSite MPI datatype from 11 to 12 fields by
  // registering the chain_step int field adjacent to parent_nuclide. All
  // displacements computed via MPI_Get_address (never hardcoded). Without
  // this extension, MPI ranks under D1SF-ON exchanging SourceSites would
  // silently corrupt chain_step values across rank boundaries (the receive
  // buffer would not include the chain_step bytes, yet receiver structs
  // have a chain_step slot — undefined behavior). The original design did
  // not enumerate this touch-point; this registration closes the gap.
  //
  // Method F: the SAME hazard exists, with an even worse
  // failure signature, for the five composite-tuple ints
  // fission_parent_alpha / reaction_mt / fission_product_K / fission_line_L /
  // incident_energy_bin declared in particle_data.h under
  // OPENMC_D1SF_METHOD_F. Before this fix the registration had only two
  // branches (METHOD_D on / off) and NO METHOD_F branch at all; such a
  // registration covers 11 or 12 fields of the 16- or 17-field Method-F
  // struct. Because the five F fields sit BEFORE parent_id / progeny_id,
  // omitting them does NOT shorten the datatype extent — it punches a
  // 20-byte HOLE (five 4-byte ints) into the middle of it. Every cross-rank
  // SourceSite exchange would silently drop the (α, r, K, L, E_b) tuple (the
  // receiving struct keeps whatever its constructor left there, i.e. the
  // -1 sentinels), so Method-F tallies would lose all fission-parent
  // attribution for any site that crossed a rank boundary — with no
  // diagnostic, because the pre-existing extent-only sanity check cannot
  // see an interior hole (see the fail-fast block below).
  //
  // The single flag-aware registration path below covers all four macro
  // combinations, and every displacement still comes from
  // MPI_Get_address (no offsetof, no hardcoded arithmetic):
  //   (D off, F off) = 11 fields    (D on,  F off) = 12 fields
  //   (D off, F on)  = 16 fields    (D on,  F on)  = 17 fields
  // Registration order MUST follow the struct declaration order in
  // include/openmc/particle_data.h (SourceSite).
  // ---------------------------------------------------------------------
#ifdef OPENMC_D1SF_METHOD_D
  constexpr int N_SOURCE_SITE_FIELDS_D1SF_D = 1; // chain_step
#else
  constexpr int N_SOURCE_SITE_FIELDS_D1SF_D = 0;
#endif
#ifdef OPENMC_D1SF_METHOD_F
  constexpr int N_SOURCE_SITE_FIELDS_D1SF_F = 5; // (α, r, K, L, E_b)
#else
  constexpr int N_SOURCE_SITE_FIELDS_D1SF_F = 0;
#endif
  constexpr int N_SOURCE_SITE_FIELDS =
    11 + N_SOURCE_SITE_FIELDS_D1SF_D + N_SOURCE_SITE_FIELDS_D1SF_F;

  MPI_Aint disp[N_SOURCE_SITE_FIELDS];
  int blocks[N_SOURCE_SITE_FIELDS];
  MPI_Datatype types[N_SOURCE_SITE_FIELDS];
  int n_fields = 0;

  // Register one SourceSite member: absolute address via MPI_Get_address,
  // block length, MPI element type. The ``void*`` parameter matches both
  // the MPI-2 (``void*``) and MPI-3 (``const void*``) declarations of
  // MPI_Get_address.
  //
  // The bounds guard is not decoration: check (0) below only
  // detects UNDER-registration, because it runs after the fact. An added
  // add_field call without a matching bump of the count constants would
  // otherwise write past the end of these stack arrays — undefined
  // behaviour BEFORE any check gets to run. fatal_error is [[noreturn]]
  // (error.h L36), so control never reaches the writes below it.
  auto add_field = [&](void* addr, int block, MPI_Datatype type) {
    if (n_fields >= N_SOURCE_SITE_FIELDS) {
      fatal_error("D1S-F: MPI SourceSite over-registration; more add_field "
                  "calls than N_SOURCE_SITE_FIELDS — the method-flag field "
                  "counts were not updated alongside the registration list. "
                  "See the SourceSite MPI notes in initialize.cpp.");
    }
    MPI_Get_address(addr, &disp[n_fields]);
    blocks[n_fields] = block;
    types[n_fields] = type;
    ++n_fields;
  };

  add_field(&b.r, 3, MPI_DOUBLE);
  add_field(&b.u, 3, MPI_DOUBLE);
  add_field(&b.E, 1, MPI_DOUBLE);
  add_field(&b.time, 1, MPI_DOUBLE);
  add_field(&b.wgt, 1, MPI_DOUBLE);
  add_field(&b.delayed_group, 1, MPI_INT);
  add_field(&b.surf_id, 1, MPI_INT);
  add_field(&b.particle, 1, MPI_INT);
  add_field(&b.parent_nuclide, 1, MPI_INT);
#ifdef OPENMC_D1SF_METHOD_D
  add_field(&b.chain_step, 1, MPI_INT);
#endif
#ifdef OPENMC_D1SF_METHOD_F
  add_field(&b.fission_parent_alpha, 1, MPI_INT);
  add_field(&b.reaction_mt, 1, MPI_INT);
  add_field(&b.fission_product_K, 1, MPI_INT);
  add_field(&b.fission_line_L, 1, MPI_INT);
  add_field(&b.incident_energy_bin, 1, MPI_INT);
#endif
  add_field(&b.parent_id, 1, MPI_LONG);
  add_field(&b.progeny_id, 1, MPI_LONG);

  for (int i = n_fields - 1; i >= 0; --i) {
    disp[i] -= disp[0];
  }

  // ---------------------------------------------------------------------
  // DISPLACEMENT check — run BEFORE committing the datatype.
  //
  // Checks (0)-(3) below are all count- or size-based, and every Method F
  // member is an ``int``. So the five near-identical, copy-pasted
  // registration lines are a live re-entry point for exactly the class of
  // defect fixed above: register fission_product_K twice and omit
  // fission_line_L and the count, payload size and extent stay unchanged; every
  // one of those checks passes while the wire layout is silently wrong.
  //
  // Displacements are the one thing that cannot be faked by a duplicate:
  // two registrations of the same member produce the same displacement,
  // and a swapped pair produces a decreasing one. Requiring each field to
  // begin at or after the end of its predecessor therefore rejects
  // duplication, transposition and overlap alike — without a second
  // hand-written member list, which would merely add another surface to
  // copy-paste wrong.
  // ---------------------------------------------------------------------
  for (int i = 1; i < n_fields; ++i) {
    int elem_size;
    MPI_Type_size(types[i - 1], &elem_size);
    const MPI_Aint prev_end =
      disp[i - 1] + static_cast<MPI_Aint>(blocks[i - 1]) * elem_size;
    if (disp[i] < prev_end) {
      fatal_error("D1S-F: MPI SourceSite displacements are not strictly "
                  "increasing / non-overlapping; a member is registered "
                  "twice, out of order, or overlapping its neighbour — "
                  "silent wrong wire layout. See the DISPLACEMENT check in "
                  "initialize.cpp.");
    }
  }

  MPI_Type_create_struct(n_fields, blocks, disp, types, &mpi::source_site);
  MPI_Type_commit(&mpi::source_site);

  // ---------------------------------------------------------------------
  // Fail-fast: the committed datatype must describe EVERY SourceSite
  // field. Fail-fast via fatal_error (openmc/error.h, already included) —
  // the project's existing error channel, rather than <cassert>, so no new
  // system include is introduced.
  //
  // (0) FIELD-COUNT check: the number of add_field calls actually executed
  //     must equal the compile-time count derived from the method flags.
  //     Catches an #ifdef skew between the two.
  //
  // (1) SIZE check — THE INTERIOR-HOLE DETECTOR. MPI_Type_size returns the
  //     number of bytes the datatype actually describes, i.e. the sum over
  //     the registered blocks; it excludes struct padding AND excludes any
  //     field that was never registered. Comparing it against the sum of
  //     the member sizeofs therefore detects a missing (or duplicated)
  //     field ANYWHERE in the struct, including in the middle.
  //
  //     An extent-only check provably cannot do this. Both Method D's
  //     chain_step and Method F's five tuple ints are declared BEFORE
  //     parent_id / progeny_id, so omitting them leaves the extent
  //     (first byte → last byte + trailing padding) unchanged; the
  //     earlier extent-only check at this spot passed while 16 bytes of Method F
  //     metadata were being dropped on the wire. Hence this size check,
  //     not merely a tightened extent check.
  //
  // (2) PADDING-BOUND check — independent of the member list used in (1).
  //     Bounds the bytes the datatype does NOT describe: registered_bytes
  //     may never exceed sizeof(SourceSite), and the shortfall must stay
  //     strictly below alignof(SourceSite), since the only padding this
  //     struct is permitted to contain is the alignment gap in front of
  //     the trailing int64_t pair.
  //
  //     SCOPE — corrected after a review found the previous claim
  //     here ("a member added to the struct but registered nowhere, and
  //     also forgotten in (1)'s sum, still trips this bound") to be FALSE.
  //     It catches such a member only when the member ENLARGES the struct.
  //     A member small enough to fit inside the existing alignment gap is
  //     invisible to it: with Method D on there are 4 spare bytes in front
  //     of parent_id, so an int added there leaves sizeof, the extent, the
  //     registered byte count and the gap all unchanged, and checks
  //     (0)-(3) all pass. That residual case is real and is NOT closed by
  //     any runtime check here.
  //
  //     What bounds it: the compile-time layout assertions above this
  //     function pin every member to the end of its predecessor, so that
  //     single alignment gap is the ONLY position in the struct where a
  //     new member can be added without breaking the build. Anywhere else
  //     — front, middle, after parent_id, appended at the end — shifts a
  //     pinned offset and fails to compile. The last hole is left open
  //     deliberately rather than papered over.
  //
  // (3) EXTENT check — pre-existing, retained: the extent must
  //     span the whole struct so a single MPI_Send/Recv transfers exactly
  //     one complete SourceSite.
  //
  // See also the DISPLACEMENT check above, which runs
  // before the datatype is committed and is the only check here that can
  // detect a duplicated or transposed registration.
  // ---------------------------------------------------------------------
  {
    if (n_fields != N_SOURCE_SITE_FIELDS) {
      fatal_error("D1S-F: MPI SourceSite registered field count != "
                  "compile-time field count; method-flag / registration "
                  "skew — silent cross-rank corruption risk. See the "
                  "SourceSite MPI notes in initialize.cpp.");
    }

    // Sum of the member sizes actually registered above, one term per
    // add_field call, in the same order and under the same #ifdefs.
    const size_t expected_bytes = sizeof(b.r) + sizeof(b.u) + sizeof(b.E) +
                                  sizeof(b.time) + sizeof(b.wgt) +
                                  sizeof(b.delayed_group) + sizeof(b.surf_id) +
                                  sizeof(b.particle) + sizeof(b.parent_nuclide)
#ifdef OPENMC_D1SF_METHOD_D
                                  + sizeof(b.chain_step)
#endif
#ifdef OPENMC_D1SF_METHOD_F
                                  + sizeof(b.fission_parent_alpha) +
                                  sizeof(b.reaction_mt) +
                                  sizeof(b.fission_product_K) +
                                  sizeof(b.fission_line_L) +
                                  sizeof(b.incident_energy_bin)
#endif
                                  + sizeof(b.parent_id) + sizeof(b.progeny_id);

    int mpi_size;
    MPI_Type_size(mpi::source_site, &mpi_size);
    if (mpi_size < 0 || static_cast<size_t>(mpi_size) != expected_bytes) {
      fatal_error("D1S-F: MPI SourceSite datatype size != sum of registered "
                  "field sizes; a struct field is missing from (or duplicated "
                  "in) the MPI datatype — silent cross-rank corruption risk "
                  "(an interior hole is invisible to an extent check). See the "
                  "SourceSite MPI notes in initialize.cpp.");
    }

    if (static_cast<size_t>(mpi_size) > sizeof(SourceSite) ||
        (sizeof(SourceSite) - static_cast<size_t>(mpi_size)) >=
          alignof(SourceSite)) {
      fatal_error("D1S-F: MPI SourceSite registered bytes vs sizeof gap "
                  "exceeds the maximum possible struct padding; an "
                  "unregistered struct field is present — silent cross-rank "
                  "corruption risk. See the SourceSite MPI notes in initialize.cpp.");
    }

    MPI_Aint mpi_lb, mpi_ext;
    MPI_Type_get_extent(mpi::source_site, &mpi_lb, &mpi_ext);
    if (static_cast<size_t>(mpi_ext) < sizeof(SourceSite)) {
      fatal_error("D1S-F: MPI SourceSite extent < sizeof(SourceSite); "
                  "field count / displacement mismatch — silent cross-rank "
                  "corruption risk. See the SourceSite MPI notes in "
                  "initialize.cpp.");
    }
  }

#else
  MPI_Aint disp[11];
  MPI_Get_address(&b.r, &disp[0]);
  MPI_Get_address(&b.u, &disp[1]);
  MPI_Get_address(&b.E, &disp[2]);
  MPI_Get_address(&b.time, &disp[3]);
  MPI_Get_address(&b.wgt, &disp[4]);
  MPI_Get_address(&b.delayed_group, &disp[5]);
  MPI_Get_address(&b.surf_id, &disp[6]);
  MPI_Get_address(&b.particle, &disp[7]);
  MPI_Get_address(&b.parent_nuclide, &disp[8]);
  MPI_Get_address(&b.parent_id, &disp[9]);
  MPI_Get_address(&b.progeny_id, &disp[10]);
  for (int i = 10; i >= 0; --i) {
    disp[i] -= disp[0];
  }

  int blocks[] {3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  MPI_Datatype types[] {MPI_DOUBLE, MPI_DOUBLE, MPI_DOUBLE, MPI_DOUBLE,
    MPI_DOUBLE, MPI_INT, MPI_INT, MPI_INT, MPI_INT, MPI_LONG, MPI_LONG};
  MPI_Type_create_struct(11, blocks, disp, types, &mpi::source_site);
  MPI_Type_commit(&mpi::source_site);
#endif

  CollisionTrackSite bc;
  MPI_Aint dispc[16];
  MPI_Get_address(&bc.r, &dispc[0]);             // double
  MPI_Get_address(&bc.u, &dispc[1]);             // double
  MPI_Get_address(&bc.E, &dispc[2]);             // double
  MPI_Get_address(&bc.dE, &dispc[3]);            // double
  MPI_Get_address(&bc.time, &dispc[4]);          // double
  MPI_Get_address(&bc.wgt, &dispc[5]);           // double
  MPI_Get_address(&bc.event_mt, &dispc[6]);      // int
  MPI_Get_address(&bc.delayed_group, &dispc[7]); // int
  MPI_Get_address(&bc.cell_id, &dispc[8]);       // int
  MPI_Get_address(&bc.nuclide_id, &dispc[9]);    // int
  MPI_Get_address(&bc.material_id, &dispc[10]);  // int
  MPI_Get_address(&bc.universe_id, &dispc[11]);  // int
  MPI_Get_address(&bc.n_collision, &dispc[12]);  // int
  MPI_Get_address(&bc.particle, &dispc[13]);     // int
  MPI_Get_address(&bc.parent_id, &dispc[14]);    // int64_t
  MPI_Get_address(&bc.progeny_id, &dispc[15]);   // int64_t
  for (int i = 15; i >= 0; --i) {
    dispc[i] -= dispc[0];
  }

  int blocksc[] = {3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  MPI_Datatype typesc[] = {MPI_DOUBLE, MPI_DOUBLE, MPI_DOUBLE, MPI_DOUBLE,
    MPI_DOUBLE, MPI_DOUBLE, MPI_INT, MPI_INT, MPI_INT, MPI_INT, MPI_INT,
    MPI_INT, MPI_INT, MPI_INT, MPI_INT64_T, MPI_INT64_T};

  MPI_Type_create_struct(
    16, blocksc, dispc, typesc, &mpi::collision_track_site);
  MPI_Type_commit(&mpi::collision_track_site);
}
#endif // OPENMC_MPI

int parse_command_line(int argc, char* argv[])
{
  int last_flag = 0;
  for (int i = 1; i < argc; ++i) {
    std::string arg {argv[i]};
    if (arg[0] == '-') {
      if (arg == "-p" || arg == "--plot") {
        settings::run_mode = RunMode::PLOTTING;
        settings::check_overlaps = true;

      } else if (arg == "-n" || arg == "--particles") {
        i += 1;
        settings::n_particles = std::stoll(argv[i]);

      } else if (arg == "-e" || arg == "--event") {
        settings::event_based = true;
      } else if (arg == "-r" || arg == "--restart") {
        i += 1;
        // Check what type of file this is
        hid_t file_id = file_open(argv[i], 'r', true);
        std::string filetype;
        read_attribute(file_id, "filetype", filetype);
        file_close(file_id);

        // Set path and flag for type of run
        if (filetype == "statepoint") {
          settings::path_statepoint = argv[i];
          settings::path_statepoint_c = settings::path_statepoint.c_str();
          settings::restart_run = true;
        } else if (filetype == "particle restart") {
          settings::path_particle_restart = argv[i];
          settings::particle_restart_run = true;
        } else {
          auto msg =
            fmt::format("Unrecognized file after restart flag: {}.", filetype);
          strcpy(openmc_err_msg, msg.c_str());
          return OPENMC_E_INVALID_ARGUMENT;
        }

        // If its a restart run check for additional source file
        if (settings::restart_run && i + 1 < argc) {
          // Check if it has extension we can read
          if (ends_with(argv[i + 1], ".h5")) {

            // Check file type is a source file
            file_id = file_open(argv[i + 1], 'r', true);
            read_attribute(file_id, "filetype", filetype);
            file_close(file_id);
            if (filetype != "source") {
              std::string msg {
                "Second file after restart flag must be a source file"};
              strcpy(openmc_err_msg, msg.c_str());
              return OPENMC_E_INVALID_ARGUMENT;
            }

            // It is a source file
            settings::path_sourcepoint = argv[i + 1];
            i += 1;

          } else {
            // Source is in statepoint file
            settings::path_sourcepoint = settings::path_statepoint;
          }

        } else {
          // Source is assumed to be in statepoint file
          settings::path_sourcepoint = settings::path_statepoint;
        }

      } else if (arg == "-g" || arg == "--geometry-debug") {
        settings::check_overlaps = true;
      } else if (arg == "-c" || arg == "--volume") {
        settings::run_mode = RunMode::VOLUME;
      } else if (arg == "-s" || arg == "--threads") {
        // Read number of threads
        i += 1;

#ifdef _OPENMP
        // Read and set number of OpenMP threads
        int n_threads = std::stoi(argv[i]);
        if (n_threads < 1) {
          std::string msg {"Number of threads must be positive."};
          strcpy(openmc_err_msg, msg.c_str());
          return OPENMC_E_INVALID_ARGUMENT;
        }
        omp_set_num_threads(n_threads);
#else
        if (mpi::master) {
          warning("Ignoring number of threads specified on command line.");
        }
#endif

      } else if (arg == "-?" || arg == "-h" || arg == "--help") {
        print_usage();
        return OPENMC_E_UNASSIGNED;

      } else if (arg == "-v" || arg == "--version") {
        print_version();
        print_build_info();
        return OPENMC_E_UNASSIGNED;

      } else if (arg == "-t" || arg == "--track") {
        settings::write_all_tracks = true;

      } else {
        fmt::print(stderr, "Unknown option: {}\n", argv[i]);
        print_usage();
        return OPENMC_E_UNASSIGNED;
      }

      last_flag = i;
    }
  }

  // Determine directory where XML input files are
  if (argc > 1 && last_flag < argc - 1) {
    settings::path_input = std::string(argv[last_flag + 1]);

    // check that the path is either a valid directory or file
    if (!dir_exists(settings::path_input) &&
        !file_exists(settings::path_input)) {
      fatal_error(fmt::format(
        "The path specified to the OpenMC executable '{}' does not exist.",
        settings::path_input));
    }

    // Add slash at end of directory if it isn't there
    if (!ends_with(settings::path_input, "/") &&
        dir_exists(settings::path_input)) {
      settings::path_input += "/";
    }
  }

  return 0;
}

bool read_model_xml()
{
  std::string model_filename = settings::path_input;

  // if the current filename is a directory, append the default model filename
  if (model_filename.empty() || dir_exists(model_filename))
    model_filename += "model.xml";

  // if this file doesn't exist, stop here
  if (!file_exists(model_filename))
    return false;

  // try to process the path input as an XML file
  pugi::xml_document doc;
  if (!doc.load_file(model_filename.c_str())) {
    fatal_error(fmt::format(
      "Error reading from single XML input file '{}'", model_filename));
  }

  pugi::xml_node root = doc.document_element();

  // Read settings
  if (!check_for_node(root, "settings")) {
    fatal_error("No <settings> node present in the model.xml file.");
  }
  auto settings_root = root.child("settings");

  // Verbosity
  if (check_for_node(settings_root, "verbosity")) {
    settings::verbosity = std::stoi(get_node_value(settings_root, "verbosity"));
  }

  // To this point, we haven't displayed any output since we didn't know what
  // the verbosity is. Now that we checked for it, show the title if necessary
  if (mpi::master) {
    if (settings::verbosity >= 2)
      title();
  }

  write_message(
    fmt::format("Reading model XML file '{}' ...", model_filename), 5);

  read_settings_xml(settings_root);

  // If other XML files are present, display warning
  // that they will be ignored
  auto other_inputs = {"materials.xml", "geometry.xml", "settings.xml",
    "tallies.xml", "plots.xml"};
  for (const auto& input : other_inputs) {
    if (file_exists(settings::path_input + input)) {
      warning((fmt::format("Other XML file input(s) are present. These files "
                           "may be ignored in favor of the {} file.",
        model_filename)));
      break;
    }
  }

  // Read data from chain file
  read_chain_file_xml();

  // Read materials and cross sections
  if (!check_for_node(root, "materials")) {
    fatal_error(fmt::format(
      "No <materials> node present in the {} file.", model_filename));
  }

  if (settings::run_mode != RunMode::PLOTTING) {
    read_cross_sections_xml(root.child("materials"));
  }
  read_materials_xml(root.child("materials"));

  // Read geometry
  if (!check_for_node(root, "geometry")) {
    fatal_error(fmt::format(
      "No <geometry> node present in the {} file.", model_filename));
  }
  read_geometry_xml(root.child("geometry"));

  // Final geometry setup and assign temperatures
  finalize_geometry();

  // Finalize cross sections having assigned temperatures
  finalize_cross_sections();

  // Compute cell density multipliers now that material densities
  // have been finalized (from geometry_aux.h)
  finalize_cell_densities();

  if (check_for_node(root, "tallies"))
    read_tallies_xml(root.child("tallies"));

  // Initialize distribcell_filters
  prepare_distribcell();

  if (check_for_node(root, "plots")) {
    read_plots_xml(root.child("plots"));
  } else {
    // When no <plots> element is present in the model.xml file, check for a
    // regular plots.xml file
    std::string filename = settings::path_input + "plots.xml";
    if (file_exists(filename)) {
      read_plots_xml();
    }
  }

  finalize_variance_reduction();

  return true;
}

void read_separate_xml_files()
{
  read_settings_xml();
  if (settings::run_mode != RunMode::PLOTTING) {
    read_cross_sections_xml();
  }

  // Read data from chain file
  read_chain_file_xml();

  read_materials_xml();
  read_geometry_xml();

  // Final geometry setup and assign temperatures
  finalize_geometry();

  // Finalize cross sections having assigned temperatures
  finalize_cross_sections();

  // Compute cell density multipliers now that material densities
  // have been finalized (from geometry_aux.h)
  finalize_cell_densities();

  read_tallies_xml();

  // Initialize distribcell_filters
  prepare_distribcell();

  // Read the plots.xml regardless of plot mode in case plots are requested
  // via the API
  read_plots_xml();

  finalize_variance_reduction();
}

void initial_output()
{
  // write initial output
  if (settings::run_mode == RunMode::PLOTTING) {
    // Read plots.xml if it exists
    if (mpi::master && settings::verbosity >= 5)
      print_plot();

  } else {
    // Write summary information
    if (mpi::master && settings::output_summary)
      write_summary();

    // Warn if overlap checking is on
    if (mpi::master && settings::check_overlaps) {
      warning("Cell overlap checking is ON.");
    }
  }
}

} // namespace openmc
