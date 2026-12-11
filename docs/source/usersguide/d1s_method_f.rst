..
   Developer: Sunghwan Yun
   Institution: KAERI

.. _usersguide_d1s_method_f:

=================
D1S-F: User Guide
=================

This guide describes how a D1S-F calculation is set up and run through the
Python API. The method and the quantities named here are described in
:ref:`methods_method_f`.

.. contents:: Page Contents
   :depth: 1
   :local:

1. Overview
===========

The Python driver uses two function calls, both in
``openmc.deplete.d1s_unified_driver``, to prepare and run a D1S-F
calculation:

1. ``prepare_unified_driver`` computes, for the given reactions and
   irradiation history, the delayed gamma emission coefficients
   :math:`q_\ell(t_{\mathrm c})` at the selected cooling times, their maxima
   :math:`q_\ell^{\max}`, the sampling distribution of each reaction and the
   scaling factors :math:`q_\ell(t_{\mathrm c})/q_\ell^{\max}`. It replaces
   each dose tally of the model by a tally that resolves the line identifier.
2. ``run_unified_driver`` passes these tables to the library, runs the coupled
   neutron and photon transport, and returns the dose rate at each selected
   cooling time with its standard error.

The C++ library performs the single coupled calculation of neutron and
photon transport, in which D1S-F generates decay photons at neutron collision
points. The tables reach the library only through its C API, inside the
process that runs the transport, so a D1S-F calculation is started from a
Python script with ``openmc.lib``; the ``openmc`` executable has no input for
these tables and generates no D1S-F photons.

2. Requirements
===============

- The build and the Python package described in ``README.md``. The C++ code of
  D1S-F is compiled when the CMake option ``OPENMC_D1SF_METHOD_F`` is on, as in
  that build.
- mpi4py built against the MPI library of the build.
- A depletion chain file with the reactions, independent fission yields and
  decay data of the nuclides in the calculation.

3. Model
========

The model is an OpenMC model in eigenvalue or fixed-source mode with photon
transport and decay photons:

.. code-block:: python

   model.settings.photon_transport = True
   model.settings.use_decay_photons = True
   model.settings.cutoff = {'energy_photon': 1.0e5}

With ``use_decay_photons``, the non-fission reactions generate decay photons
instead of prompt photons. Fission generates its decay photons in either case.
``energy_photon`` is the photon creation cutoff :math:`E_{\gamma,0}` [eV]: a
photon is generated only for a sampled line at or above it, and, as in OpenMC,
a photon whose energy falls below it during transport is ended. In fixed-source
mode the strengths of the sources must sum to one; the source rate enters
through the normalization of section 6.

A dose tally is an ordinary tally with a spatial filter, a ``ParticleFilter``
for photons and an ``EnergyFunctionFilter`` holding the dose coefficients:

.. code-block:: python

   energy, coeff = openmc.data.dose_coefficients(
       'photon', geometry='AP', data_source='icrp74')
   dose = openmc.Tally(name='dose')
   dose.filters = [openmc.CellFilter([cell]),
                   openmc.ParticleFilter(['photon']),
                   openmc.EnergyFunctionFilter(energy, coeff)]
   dose.scores = ['flux']
   model.tallies = openmc.Tallies([dose])

``prepare_unified_driver`` replaces every tally that has an
``EnergyFunctionFilter`` by a tally with the same filters, scores and
estimator, without a ``ParentNuclideFilter`` if the original has one, and with
a ``FissionParentFilter`` appended (section 8). The new tally has the name of
the original with ``_unified`` added.

4. Reactions
============

The reactions are given as a list of roots ``(nuclide, MT, b)``: the target
nuclide :math:`m` by its OpenMC name, the neutron reaction :math:`r` by its MT
number (18 for fission) and, for fission, the index ``b`` of the
incident-energy range. ``b`` is 0 for every other reaction:

.. code-block:: python

   energy_grid_eV = [0.0253, 5.0e5, 1.4e7]
   roots = [('Co59', 102, 0),
            ('U235', 18, 0), ('U235', 18, 1), ('U235', 18, 2)]

The incident-energy ranges of fission are set by ``energy_grid_eV``, which is
passed to ``prepare_unified_driver`` (section 7). A fission at incident energy
:math:`E` belongs to the range ``b`` of the largest grid point not above
:math:`E`, and to range 0 below the first point. Range ``b`` uses the
independent fission yields of the chain file interpolated, linearly in
:math:`\log E`, to ``energy_grid_eV[b]``; outside the tabulated energies of a
nuclide, its nearest tabulated yields are used. When ``energy_grid_eV`` is not
given, the grid is the set of incident energies at which the chain file gives
fission yields for the fissioning nuclides of the roots.

5. Irradiation History
======================

The irradiation from 0 to :math:`t_{\mathrm I}` is divided into intervals of
constant power :math:`P_k`, with :math:`P_0` the reference power. The history
is given as a dictionary:

.. code-block:: python

   edges = [0.0, 2.0e7, 3.0e7]          # interval boundaries [s]
   power_ratio = [1.0, 0.5]             # P_k / P_0 of each interval
   history_request = {
       'mode': 'reference_supplied',
       'scope_id': 'cell-1',
       'edges_s': edges,
       'rates_per_s': {root: [rate * p for p in power_ratio]
                       for root, rate in reference_rates.items()},
       'reference_rates_per_s': reference_rates,
       'source_records': {'reference_rates': 'eigenvalue calculation'},
   }

- ``edges_s`` are the interval boundaries [s], from 0 to :math:`t_{\mathrm I}`.
- ``reference_rates_per_s`` gives, for each root, its reaction rate at the
  reference power in the region of the calculation [reactions/s]. Each rate
  must be positive. Section 6 shows how these rates are obtained.
- ``rates_per_s`` gives, for each root, its reaction rate in each interval
  [reactions/s]. Under assumption 1 of :ref:`methods_method_f`, this is the
  reference rate scaled by the relative power :math:`P_k/P_0`.
- ``scope_id`` names the region and case to which the rates belong, and
  ``source_records`` records where the rates come from. Both are stored with
  the tables.

6. Source Normalization
=======================

The source rate :math:`S` at the reference power converts the dose per source
particle to a dose rate. In fixed-source mode, :math:`S` is the specified
source strength, and the reaction rates per source particle are tallied in a
calculation of the fixed-source model. In eigenvalue mode, :math:`S` is the
fission rate at the reference power divided by the mean number of fissions in
the region per source particle; that mean number and the reaction rates per
source particle are estimated from an eigenvalue calculation of the same
model, as in the example below. Either calculation is run before the D1S-F
calculation. It tallies, in the region of the D1S-F calculation, the reaction
rate of each root per source particle: nuclide :math:`m` with the score given
by the MT number and, for fission, an ``EnergyFilter`` with these edges:

.. code-block:: python

   import math
   import sys
   fission_edges = [0.0]
   fission_edges += [math.nextafter(e, -math.inf) for e in energy_grid_eV[1:]]
   fission_edges += [sys.float_info.max]

These edges put every incident energy in the same range as D1S-F (section 4).
An ``EnergyFilter`` puts an energy equal to one of its interior edges in the
bin below, so the grid points themselves are not used as edges. The example
below is for eigenvalue mode:

.. code-block:: python

   S = fission_rate / fissions_per_source      # [source particles/s]
   reference_rates = {root: S * r for root, r in rates_per_source.items()}
   normalization = {
       'numerator_per_s': fission_rate,
       'denominator_per_source': fissions_per_source,
       'transport_root_rates_per_source': rates_per_source,
       'source_records': ['eigenvalue calculation'],
       'rtol': 0.0,
       'atol': 0.0,
   }

- ``numerator_per_s`` / ``denominator_per_source`` is :math:`S`. In eigenvalue
  mode, ``numerator_per_s`` is the fission rate at the reference power
  [fissions/s] and ``denominator_per_source`` the mean number of fissions in
  the region per source particle. In fixed-source mode, ``numerator_per_s`` is
  the source strength [particles/s] and ``denominator_per_source`` is 1.
- ``transport_root_rates_per_source`` gives, for each root, its reaction rate
  per source particle.
- Before transport, the driver checks for each root that :math:`S` times this
  rate equals the reference rate of section 5 within the relative tolerance
  ``rtol`` and the absolute tolerance ``atol`` [reactions/s], so that the
  history and the source rate refer to the same reference power. When the
  reference rates are computed from :math:`S` as above, the two values are
  equal and ``rtol`` and ``atol`` are 0.

7. Running the Calculation
==========================

Every MPI process runs the same script:

.. code-block:: python

   from mpi4py import MPI
   import openmc
   from openmc.mpi import comm
   from openmc.deplete.d1s_unified_driver import (
       prepare_unified_driver, run_unified_driver)

   expected_ranks = 8
   if comm.size != expected_ranks:
       raise RuntimeError(f'{comm.size} MPI processes, '
                          f'expected {expected_ranks}')

   model = openmc.Model.from_xml()
   # settings and dose tallies of section 3, roots of section 4,
   # history_request of section 5 and normalization of section 6

   table, frozen, doses = prepare_unified_driver(
       model, roots=roots, history_request=history_request,
       cooling_times=[86400.0, 864000.0], chain_file='chain.xml',
       energy_grid_eV=energy_grid_eV)
   result = run_unified_driver(
       model, table, frozen, doses, cwd='run', normalization=normalization,
       session_kwargs={'args': ['-s', '16'], 'intracomm': MPI.COMM_WORLD})

``openmc.mpi.comm`` is the communicator that the Python package uses; the check
stops the script when the package does not see the MPI processes of the run.

``prepare_unified_driver`` takes the cooling times [s], the chain file, the
fission grid ``energy_grid_eV`` and ``relative_cutoff`` (default ``1e-15``),
the line selection of section 6.3 of :ref:`methods_method_f`. It returns the
tables, the scaling factors at each cooling time and the new dose tallies. When
no line enters the tables, the factors and tallies are empty and
``run_unified_driver`` is not called.

``run_unified_driver`` requires that the OpenMC library is not initialized
when it is called. ``cwd`` is the directory of the run files.
``session_kwargs`` is passed to ``openmc.lib.TemporarySession``: ``args`` are
command-line arguments of OpenMC (``-s`` sets the number of OpenMP threads of
each process) and ``intracomm`` is the MPI communicator. The optional
``raw_store``, a new HDF5 file, receives the tally increments of each batch
instead of memory.

On the first MPI process, ``result['status']`` is ``'CAPTURED'`` when the
batch tallies were collected, and ``result['reductions']`` holds one entry for
each spatial bin (``detector_bin``) and score (``score_column``) of each dose
tally and each cooling time (``cooling_index``). The ``'mean'`` and
``'std_dev'`` of an entry's ``'result'`` are the dose rate and its standard
error, computed from the batch sums over all line identifiers. The other
processes return ``'NONMASTER'`` and no reductions. With the ``flux`` score
and dose coefficients in pSv cm², both are in pSv cm³/s; divided by the cell
volume [cm³], they are the dose rate averaged over the cell and its standard
error [pSv/s].

``settings.reduce_tallies`` must stay ``True``, the OpenMC default; otherwise
the status is ``'UNSUPPORTED'``. The standard error needs at least two
realizations (active batches); with one, the mean is given without it.

The script is run with the MPI launcher of the build, for example with 8
processes of 16 threads each:

.. code-block:: sh

   export OMP_NUM_THREADS=16 OMP_STACKSIZE=512M
   export OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml
   mpiexec -n 8 --bind-to none -x OMP_NUM_THREADS -x OMP_STACKSIZE \
       -x OPENMC_CROSS_SECTIONS "$VENV/bin/python" d1sf_run.py

``expected_ranks`` in the script is the number of processes given by ``-n``,
and ``-s`` the number of threads given by ``OMP_NUM_THREADS``; set them
together for your machine.

8. FissionParentFilter
======================

The tallies made by ``prepare_unified_driver`` carry an
``openmc.FissionParentFilter`` as their last filter. Its bins are the line
identifiers kept in the tables, each a key of five integers
``(alpha, r, K, L, E_b)``: the ZAI of the target nuclide :math:`m`, the MT
number of the reaction, the ZAI of the emitting nuclide :math:`i`, the index
of the gamma line and the index of the incident-energy range (0 for every
reaction other than fission). In ``tallies.xml`` the filter has the type
``fissionparent``, its ``bins`` are the keys as ``5*N`` integers, and its
``schema_version`` 1 and ``key_arity`` 5 are written as child elements. The
statepoint keeps the tally result of every line identifier.
