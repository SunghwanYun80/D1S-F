..
   Developer: Sunghwan Yun
   Institution: KAERI

.. _methods_method_f:

================================
D1S-F: Theory and Implementation
================================

D1S-F extends the direct one-step method (D1S) to fission products and the
decay chains of reaction products. It provides shutdown dose rates (SDDRs) from
a single coupled calculation of neutron and photon transport, including when
that calculation solves the neutron transport eigenvalue problem. For the
Python interface, see :ref:`usersguide_d1s_method_f`.

.. contents:: Chapter Contents
   :local:
   :depth: 2

1. Overview
===========

During the transport calculation, D1S-F generates decay photons at neutron
collision points to model gamma emission from neutron activation products,
fission products, and their daughter nuclides. For each neutron reaction on a
target nuclide, the direct-product vector gives the mean number of atoms of
each nuclide produced per reaction. For activation reactions, its components
are the branching ratios to the ground and metastable states, and for fission,
they are the independent fission yields. The decay matrix accounts for
radioactive decay and the production of daughter nuclides during irradiation
and cooling. At each selected cooling time, the resulting nuclide inventories
are used to determine the delayed gamma emission coefficient for each gamma
line.

For each reaction selected at a neutron collision, D1S-F samples one gamma line
from the decay data for the nuclides produced in the reaction and their
daughter nuclides and generates one weighted photon for that line. The
probability of sampling a gamma line is proportional to the maximum of its
delayed gamma emission coefficient over the selected cooling times. The
generated photons are transported in the same calculation, and their dose
contributions are tallied separately for each line identifier. After
transport, each line tally is multiplied by the ratio of the line's delayed
gamma emission coefficient at a selected cooling time to its maximum. The SDDR
at that cooling time is the sum of the scaled tallies over all line identifiers
multiplied by the source rate.

2. Delayed Gamma Emission Coefficient
=====================================

Consider a neutron reaction :math:`r` on target nuclide :math:`m` at incident
neutron energy :math:`E'`. The components of the direct-product vector
:math:`\mathbf Y_r(E')`, in atoms per reaction, are the mean numbers of atoms
of each nuclide produced directly in one reaction. Let :math:`\lambda_i` be the
decay constant of nuclide :math:`i`, and let :math:`b_{j\to i}` denote the sum
of the branching fractions over all decay modes of nuclide :math:`j` that have
nuclide :math:`i` as their target in the decay-chain data, with ground and
metastable states indexed separately. The decay matrix :math:`\mathbf A` is

.. math::

    A_{ij}=\begin{cases}-(1-b_{i\to i})\lambda_i, & i=j,\\
    b_{j\to i}\lambda_j, & i\ne j.\end{cases}

The components of the inventory vector :math:`\mathbf N(t)` are the expected
numbers of atoms present at time :math:`t` for nuclides produced directly in
the reaction or through subsequent decay. With :math:`\mathbf N(0)=\mathbf 0`,
:math:`\mathbf N(t)` satisfies

.. math::

    \frac{d\mathbf N(t)}{dt}
    =\mathbf A\mathbf N(t)
    +\int_V\int_0^\infty\Sigma_{mr}(\mathbf x,E',t)
    \phi(\mathbf x,E',t)\mathbf Y_r(E')\,dE'\,dV,

where :math:`\phi(\mathbf x,E',t)` is the scalar neutron flux at energy
:math:`E'`, at position :math:`\mathbf x` in region :math:`V`, and
:math:`\Sigma_{mr}(\mathbf x,E',t)` is the macroscopic cross section for
reaction :math:`r` on target nuclide :math:`m`. This equation has the same form
for activation and fission, including the decay chains of the produced
nuclides. The two cases differ only in the source term, which is the reaction
rate weighted by the corresponding direct-product vector.

The irradiation history from 0 to :math:`t_{\mathrm I}` is divided into
intervals :math:`[t_k,t_{k+1}]`, each at a constant power :math:`P_k`, and
:math:`P_0` denotes the reference power. Under assumption 1 of section 5, the
reaction rate for each combination of target nuclide, neutron reaction,
incident-energy range, and region is the corresponding reference reaction rate
multiplied by the relative power :math:`P_k/P_0`. The line identifier
:math:`\ell` specifies both a gamma line emitted by nuclide :math:`i` and the
associated neutron reaction :math:`r` on target nuclide :math:`m` in the
incident-energy range :math:`[E_1,E_2)`. The line intensity
:math:`N_{\mathrm p,\ell}` is the mean number of photons emitted in line
:math:`\ell` per decay of nuclide :math:`i`. Under assumption 4 of section 5,
:math:`\mathbf Y_r(E')` is constant within :math:`[E_1,E_2)` and can therefore
be factored out once the energy integral is restricted to this range. The
delayed gamma emission coefficient of line :math:`\ell` at cooling time
:math:`t_{\mathrm c}`, in photons per reaction, is

.. math::

    q_\ell(t_{\mathrm c})
    =N_{\mathrm p,\ell}\lambda_i
    \sum_k\frac{P_k}{P_0}
    \int_{t_k}^{t_{k+1}}
    \left[\exp(\mathbf A(t_{\mathrm I}+t_{\mathrm c}-t))
    \mathbf Y_r(E')\right]_i\,dt.

It is the emission rate of line :math:`\ell` at cooling time
:math:`t_{\mathrm c}` divided by the reference reaction rate for the target
nuclide and neutron reaction over the incident-energy range and region, and it
depends only on the direct-product vector, the decay data, the irradiation
history, and the cooling time. For a reaction that directly produces an
unstable nuclide :math:`i`, with the power held at the reference value
throughout irradiation, no other nuclide decaying to :math:`i`, and
:math:`b_{i\to i}=0`, the coefficient reduces to

.. math::

    q_\ell(t_{\mathrm c})
    =(\mathbf Y_r(E'))_iN_{\mathrm p,\ell}
    (1-\exp(-\lambda_it_{\mathrm I}))\exp(-\lambda_it_{\mathrm c}).

The factor
:math:`(1-\exp(-\lambda_it_{\mathrm I}))\exp(-\lambda_it_{\mathrm c})` is
the D1S time correction factor.

3. Photon Sampling
==================

Let :math:`T_{\mathrm c}` be the set of selected cooling times, and define
:math:`q_\ell^{\max}=\max_{t_{\mathrm c}\in T_{\mathrm c}}q_\ell(t_{\mathrm c})`.
For a given target nuclide :math:`m`, neutron reaction :math:`r`, and incident
neutron energy :math:`E'`, let :math:`\mathcal L_{mr}(E')` be the set of gamma
lines with :math:`q_\ell^{\max}>0`. For a reaction with such lines, the
probability of sampling line :math:`\ell` is

.. math::

    \mathrm P[L=\ell]=\frac{q_\ell^{\max}}
    {\sum_{\ell'\in\mathcal L_{mr}(E')}q_{\ell'}^{\max}},

where :math:`L` denotes the sampled line. Section 6.3 gives the lines that the
implementation keeps.

At a neutron collision with target nuclide :math:`m`, the incident neutron has
weight :math:`w` and energy :math:`E'`. Let :math:`\sigma_r` denote the
microscopic cross section for reaction :math:`r` and :math:`\sigma_{\mathrm t}`
the total microscopic cross section for nuclide :math:`m` at that collision.
The set :math:`K` of reactions included in the sampling consists of those with
:math:`\sigma_r>0` and at least one gamma line in :math:`\mathcal L_{mr}(E')`.
If :math:`K` contains non-fission reactions, let :math:`R` denote the reaction
selected uniformly at random from among them. The selection probability
:math:`\mathrm P[R=r]` is then one divided by the number of non-fission
reactions in :math:`K`. The photon weights for fission and the selected
non-fission reaction are

.. math::

    w_f=w\frac{\sigma_f}{\sigma_{\mathrm t}}
    \sum_{\ell\in\mathcal L_{mf}(E')}q_\ell^{\max},
    \qquad
    w_r=w\frac{\sigma_r/\sigma_{\mathrm t}}{\mathrm P[R=r]}
    \sum_{\ell\in\mathcal L_{mr}(E')}q_\ell^{\max}.

If fission is in :math:`K`, one gamma line is sampled for fission. For the
selected non-fission reaction, one gamma line is sampled separately. A single
collision can therefore generate up to two photons. For each sampled line, its
energy :math:`E_{\gamma,L}` is compared with the photon creation cutoff
:math:`E_{\gamma,0}`. If :math:`E_{\gamma,L}\ge E_{\gamma,0}`, a photon is
generated at the collision point with the corresponding weight, and its
direction is sampled isotropically. Otherwise, no photon is generated for that
reaction.

4. Dose and SDDR at Each Cooling Time
=====================================

For a gamma line at or above the photon creation cutoff, the sampled
contribution is scaled by :math:`q_\ell(t_{\mathrm c})/q_\ell^{\max}` for each
selected cooling time :math:`t_{\mathrm c}`. The expected photon weight after
scaling equals the collision estimate for that line evaluated with
:math:`q_\ell(t_{\mathrm c})`. Let :math:`D_\ell^{\max}` denote the mean dose
per source particle for line :math:`\ell` in a tally region, tallied with the
photon weights above, including the contributions of secondary photons with the
same line identifier.

Under assumptions 1 and 4 of section 5, :math:`q_\ell(t_{\mathrm c})` is
independent of position for a given line identifier, and the same ratio
:math:`q_\ell(t_{\mathrm c})/q_\ell^{\max}` applies to every contribution
tallied under that identifier. Because the tally mean is linear in the initial
photon weight, this ratio can be applied after transport. The dose per source
particle at cooling time :math:`t_{\mathrm c}` is

.. math::

    D(t_{\mathrm c})=\sum_\ell D_\ell^{\max}
    \frac{q_\ell(t_{\mathrm c})}{q_\ell^{\max}}.

For a specified irradiation history, the tallies from a single coupled
calculation of neutron and photon transport therefore give the dose per source
particle at every selected cooling time.

The SDDR at cooling time :math:`t_{\mathrm c}` is the product of
:math:`D(t_{\mathrm c})` and the source rate at the reference power. In
fixed-source mode, this rate is the specified source strength. In eigenvalue
mode, the line tallies are accumulated only over the active batches, and the
source rate is the fission rate at the reference power divided by the mean
number of fissions in region :math:`V` per source particle, estimated from an
eigenvalue calculation of the same model.

5. Assumptions
==============

The delayed gamma emission coefficient and the dose at each selected cooling
time are based on the following assumptions.

1. The irradiation history is assumed to be identical for all regions. In
   interval :math:`k`, the reaction rates at each position are the
   corresponding reference reaction rates scaled by the relative power
   :math:`P_k/P_0`. In the neutron transport calculation, the material
   composition is held fixed throughout irradiation.
2. The equation for :math:`\mathbf N(t)` in section 2 assumes no depletion of
   the target nuclides. The subsequent evolution of nuclides produced during
   irradiation is described by radioactive decay, without further neutron
   reactions.
3. The decay photon source consists of discrete photon lines from the decay
   data, including X-ray lines. This restriction ensures a finite set of line
   identifiers, as required for scaling the line tallies after transport. A
   photon is generated only for a sampled line with energy at or above the
   photon creation cutoff :math:`E_{\gamma,0}`.
4. D1S-F treats the direct-product vector as constant within each
   incident-energy range. The decay-chain data provide energy-independent
   branching ratios and independent fission yields tabulated at a limited
   number of incident neutron energies. The tabulated energy dependence is
   represented by the vectors assigned to the different incident-energy
   ranges.

6. Implementation
=================

6.1 Line Identifier
-------------------

Each decay photon generated by D1S-F carries its line identifier as the
five-component key ``(alpha, r, K, L, E_b)``, which is copied to its secondary
photons:

* ``alpha`` — ZAI of the target nuclide :math:`m`;
* ``r`` — MT of the neutron reaction :math:`r`, 18 for fission;
* ``K`` — ZAI of the emitting nuclide :math:`i`;
* ``L`` — index of the gamma line of nuclide ``K``;
* ``E_b`` — index of the incident-energy range :math:`[E_1,E_2)`, 0 for a
  reaction other than fission.

These fields are declared on ``ParticleData`` under
``#ifdef OPENMC_D1SF_METHOD_F`` (``include/openmc/particle_data.h``), each
brace-initialised to the unset value ``-1``. The banking site sets the key, and
the scatter, pair-production, fluorescence and bremsstrahlung descendant hooks
copy it to secondary photons. A photon carrying any ``-1`` component
contributes to no ``FissionParentFilter`` bin.

6.2 FissionParentFilter
-----------------------

``FissionParentFilter`` bins photon tally contributions by the line identifier.
It stores only the keys given to it, as a sparse list, so the product of the
five axis sizes is never allocated.

File: ``include/openmc/tallies/filter_fission_parent.h`` +
``src/tallies/filter_fission_parent.cpp`` (both wrapped in
``#ifdef OPENMC_D1SF_METHOD_F``).

The ``FilterType::FISSION_PARENT`` enumerator is appended at the tail of the
``FilterType`` enum, and the ``"fissionparent"`` factory case is added to
``src/tallies/filter.cpp``, both under ``#ifdef OPENMC_D1SF_METHOD_F``. The XML
and HDF5 serialization uses a flat ``5*N`` integer ``bins`` representation,
grouped as ``(alpha, r, K, L, E_b)``, written together with ``schema_version``
1 and ``key_arity`` 5 (child elements of the XML ``<filter>`` element; datasets
of the statepoint filter group). ``from_xml`` stops with a fatal error when the
XML does not carry these two values, when the ``bins`` length is not a multiple
of 5, and when a key has a non-positive ZAI or MT, a negative index, or an MT
other than 18 with a non-zero ``E_b``.

6.3 Coefficients and Scaling
----------------------------

``openmc.deplete.d1s.prepare_unified_tallies``, called by
``openmc.deplete.d1s_unified_driver.prepare_unified_driver``, computes, for
each line identifier, :math:`q_\ell(t_{\mathrm c})` at the selected cooling
times, :math:`q_\ell^{\max}`, the sampling distribution of each reaction and
the scaling factors :math:`q_\ell(t_{\mathrm c})/q_\ell^{\max}`. It computes
the irradiation of each interval with ``openmc.deplete.cram.Cram48Solver`` and
the cooling with ``cooling_action`` of ``openmc/deplete/_cooling_interval.py``.
``openmc.deplete.d1s_unified_driver.run_unified_driver`` passes these tables
to the library through the C API function ``openmc_unified_set_precompute_v1``
before transport. After transport, it multiplies the tally of each line
identifier in each batch by the scaling factor of each selected cooling time,
sums the products over the line identifiers as in section 4, multiplies the
sum by the source rate, and computes the standard error from these batch
sums.

In the sampling distribution of a reaction, the implementation by default
keeps a line when its :math:`q_\ell^{\max}` is greater than
``relative_cutoff`` (default ``1e-15``) times the sum of the positive
:math:`q_\ell^{\max}` of that distribution, the comparison of the stored
values being exact, and omits the other lines. The sampling probabilities and
the photon weights of section 3 are computed over the kept lines of each
distribution. The omitted share of that sum is at most ``relative_cutoff``
times the number of omitted lines. For each sampling distribution the
precompute records that share as ``f_omit_source``, together with the number
of lines that enter the cut and the number kept.

6.4 Implementation Map
----------------------

.. list-table:: D1S-F integration points
   :header-rows: 1
   :widths: 40 60

   * - Function
     - OpenMC location
   * - Irradiation history
     - ``openmc.deplete.d1s_unified_history`` (``HistoryInput``)
   * - Coefficients, sampling distributions and scaling factors
     - ``openmc/deplete/d1s_method_f_precompute.py``
       (``prepare_unified_tallies``)
   * - Line sampling, photon weights, photon generation and line identifier
     - ``src/method_f_banking.cpp`` + ``include/openmc/method_f_banking.h``,
       called from ``src/physics.cpp``
   * - Line-identifier inheritance by secondary photons
     - ``inherit_to_last_bank`` in ``src/method_f_banking.cpp``, called from
       ``src/physics.cpp``, ``src/photon.cpp``, ``src/bremsstrahlung.cpp`` and
       ``src/particle.cpp``
   * - ``FissionParentFilter``
     - ``include/openmc/tallies/filter_fission_parent.h`` +
       ``src/tallies/filter_fission_parent.cpp`` + ``openmc/filter.py`` +
       ``openmc/lib/filter.py``
   * - Preparation and run of a calculation
     - ``openmc/deplete/d1s_unified_driver.py`` (``prepare_unified_driver``,
       ``run_unified_driver``)
   * - Passing the tables to the library
     - ``install_method_f_precompute_table`` in ``openmc/deplete/d1s.py``;
       C API function ``openmc_unified_set_precompute_v1`` in
       ``src/method_f_banking.cpp`` + ``include/openmc/method_f_banking.h``
   * - Tally set-up
     - ``openmc.deplete.d1s.prepare_fission_dose_tallies``
   * - Scaling factors and source rate, fixed before transport
     - ``openmc/deplete/d1s.py`` (``freeze_unified_factors``,
       ``freeze_unified_source_normalization``)
   * - Scaling and source rate applied to the batch tallies after transport
     - ``openmc/deplete/d1s.py`` (``reduce_unified_batch_scores``)

The C++ code above is compiled only when the CMake option
``OPENMC_D1SF_METHOD_F`` is on; the build described in ``README.md`` turns it
on. A build without it has no ``"fissionparent"`` filter type. The Python tests
are in ``tests/unit_tests``, and the C++ tests of ``FissionParentFilter`` are in
``tests/cpp_unit_tests/test_fission_parent_filter.cpp``.
