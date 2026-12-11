"""Joint (ParentNuclideFilter × ChainStepFilter) tally bin
positivity for the minimal Ni-58 fixture (Method D chain walker).

Developer: Sunghwan Yun
Institution: KAERI

After running a Method D-binary fixed-
source transport with a tally carrying both ``ParentNuclideFilter(['Co58'])``
AND ``ChainStepFilter([1, 2])``:

* ``(Co58, chain_step=1)`` bin > 0 (the chain walker emplaces Co58 at
  depth 1; photons emitted; transport scores into the photon tally).
* ``(Co58, chain_step=2)`` bin == 0 (Fe58 reached at depth 2 is stable
  and has no photon emission; the walker terminates without emplacement,
  so no chain_step=2 photons exist).
* ``(*, chain_step=-1)`` impossible (ChainStepFilter rejects negative
  bins at Python-side validation).

This is the **end-to-end functional** chain-walker verification — the
xs-load-time walker correctly populates `(parent, chain_step)` metadata,
the metadata propagates through collision-time secondary banking
(physics.cpp:L1219-L1229 hook), and the tally filter pair scores
photons correctly.

Note on histories: the test uses ``HISTORIES`` (default 100,000)
which is sufficient to reach a few photons in the small Ni-58 sphere,
exercising the walker + inheritance + scoring path end-to-end. The
statistical fluctuation is high (~10% by Poisson on tens of counts) so
the assertion is qualitative (bin > 0) rather than quantitative. The
depth-1 reduction test (test_method_d_depth1_reduction.py) handles
quantitative verification against the D1S baseline.

한국어 — 결합 bin 시험. Ni-58 최소 fixture (Ni58 구, 반사 경계, 14 MeV 점광원)
로 Method D 바이너리를 사용한 고정선원 수송 후, 광자 탤리의
``ChainStepFilter × ParentNuclideFilter`` joint bin 검사. ``(Co58, 1)``
> 0, ``(Co58, 2)`` == 0 (Fe58 안정 → 광자 없음). 사슬 워커 +
metadata 상속 + ChainStepFilter scoring 의 단대단 기능 검증.

References
----------
- The walker and the 2-arg ReactionProduct ctor are active in the Method D
  binary.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import openmc


_METHOD_D_BINARY = (
    Path(__file__).resolve().parents[2]
    / 'build_d1sf_method_d' / 'lib' / 'libopenmc.so'
)
_METHOD_D_OPENMC_EXEC = (
    Path(__file__).resolve().parents[2]
    / 'build_d1sf_method_d' / 'bin' / 'openmc'
)


# Both data files are named by environment variables, D1SF_TEST_CHAIN_FILE
# and D1SF_TEST_CROSS_SECTIONS. A variable that is unset or names no file
# gives None here, and the tests that need the file are skipped.
def _data_file(variable: str) -> Path | None:
    value = os.environ.get(variable)
    return Path(value) if value and Path(value).is_file() else None


_PROJECT_CHAIN_FILE = _data_file('D1SF_TEST_CHAIN_FILE')
_PROJECT_CROSS_SECTIONS = _data_file('D1SF_TEST_CROSS_SECTIONS')

# Histories — moderate count to reach Co58 photon emission for a few
# counts per batch. Override via env for stress testing.
HISTORIES = int(float(os.environ.get('D1SF_JOINT_HISTORIES', 100_000)))
BATCHES = 10


_skip_no_binary = pytest.mark.skipif(
    not _METHOD_D_BINARY.exists() or not _METHOD_D_OPENMC_EXEC.exists(),
    reason=f'Method D binary missing at {_METHOD_D_BINARY}; the test requires '
           'the chain-walker-enabled engine (build_d1sf_method_d).',
)
_skip_no_chain = pytest.mark.skipif(
    _PROJECT_CHAIN_FILE is None,
    reason='Project chain XML missing: set D1SF_TEST_CHAIN_FILE.',
)
_skip_no_xsec = pytest.mark.skipif(
    _PROJECT_CROSS_SECTIONS is None,
    reason='Project cross-section XML missing: set D1SF_TEST_CROSS_SECTIONS.',
)


def _build_ni58_joint_model() -> openmc.Model:
    """Build the minimal Ni-58 fixture for the joint test (sufficient histories to reach
    a few Co58 photon counts in the tally).

    한국어: 결합 시험용 Ni-58 최소 fixture — 충분한 history 로 Co58 광자 몇개를
    탤리에 도달시킴.
    """
    ni58 = openmc.Material(material_id=1, name='Pure Ni-58')
    ni58.add_nuclide('Ni58', 1.0, percent_type='ao')
    ni58.set_density('g/cm3', 8.90)
    ni58.depletable = True
    materials = openmc.Materials([ni58])

    sphere = openmc.Sphere(r=10.0, boundary_type='reflective')
    cell = openmc.Cell(cell_id=1, name='Ni58 sphere', region=-sphere, fill=ni58)
    geometry = openmc.Geometry([cell])

    src = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, 0.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([14.07e6], [1.0]),
        particle='neutron',
        strength=1.0,
    )

    settings = openmc.Settings()
    settings.run_mode = 'fixed source'
    settings.source = src
    settings.batches = BATCHES
    settings.particles = HISTORIES // BATCHES
    settings.photon_transport = True
    settings.use_decay_photons = True
    settings.electron_treatment = 'ttb'

    return openmc.Model(
        materials=materials, geometry=geometry, settings=settings,
    )


@_skip_no_binary
@_skip_no_chain
@_skip_no_xsec
def test_co58_chain_step_1_bin_positive_step_2_bin_zero(tmp_path):
    """Ni-58 fixture: ``(Co58, 1)`` bin > 0; ``(Co58, 2)`` bin == 0.

    Bin 1 should have non-zero mean (the chain walker emplaces Co58 at
    depth 1; photons get tallied). Bin 2 should be exactly zero (Fe58 at
    depth 2 has no photons; walker terminates without emplacement).

    한국어: ``(Co58, 1)`` > 0; ``(Co58, 2)`` == 0.
    """
    model = _build_ni58_joint_model()
    cell_filter = openmc.CellFilter(list(model.geometry.get_all_cells().values()))
    photon_filter = openmc.ParticleFilter(['photon'])
    chain_step_filter = openmc.ChainStepFilter([1, 2])
    parent_filter = openmc.ParentNuclideFilter(['Co58'])
    tally = openmc.Tally(name='ni58_chain_step_joint')
    tally.filters = [cell_filter, photon_filter, parent_filter, chain_step_filter]
    tally.scores = ['flux']
    model.tallies = openmc.Tallies([tally])

    model_dir = tmp_path / 'joint_run'
    model_dir.mkdir()
    with openmc.config.patch('chain_file', str(_PROJECT_CHAIN_FILE)):
        with openmc.config.patch('cross_sections', str(_PROJECT_CROSS_SECTIONS)):
            output_path = model.run(
                openmc_exec=str(_METHOD_D_OPENMC_EXEC),
                cwd=str(model_dir),
            )

    with openmc.StatePoint(output_path) as sp:
        sp_tally = sp.tallies[tally.id]
        mean = sp_tally.mean.flatten()  # 1 * 1 * 1_parent * 2_chain_steps = 2
        # mean[0] = (Co58, chain_step=1)
        # mean[1] = (Co58, chain_step=2)
        assert mean[0] > 0.0, (
            f'(Co58, chain_step=1) bin is not positive ({mean[0]}); '
            f'the chain walker must emplace Co58 at depth 1 from '
            f'Ni58(n,p). Check use_decay_photons + chain file + walker '
            f'#ifdef guard.'
        )
        assert mean[1] == 0.0, (
            f'(Co58, chain_step=2) bin is nonzero ({mean[1]}); Fe58 at '
            f'chain_step=2 is stable (no photons) on the Ni-58 chain. A nonzero '
            f'bin indicates a walker regression OR a chain-XML change.'
        )


@_skip_no_binary
@_skip_no_chain
@_skip_no_xsec
def test_co58_only_metadata_propagation(tmp_path):
    """Only Co58 (not Co58_m1) appears in the Ni-58 chain-step
    bins. Probe by attaching a multi-parent filter and verifying the
    Co58_m1 row is exactly zero.

    한국어: Ni-58 fixture 에서는 Co58 만 metadata 전파 — Co58_m1 행은 정확히 0.
    """
    model = _build_ni58_joint_model()
    cell_filter = openmc.CellFilter(list(model.geometry.get_all_cells().values()))
    photon_filter = openmc.ParticleFilter(['photon'])
    chain_step_filter = openmc.ChainStepFilter([1, 2])
    # Bind to BOTH Co58 (expected) AND Co58_m1 (forbidden) to confirm the
    # discrimination at the tally level.
    parent_filter = openmc.ParentNuclideFilter(['Co58', 'Co58_m1'])
    tally = openmc.Tally(name='ni58_no_co58m1')
    tally.filters = [cell_filter, photon_filter, parent_filter, chain_step_filter]
    tally.scores = ['flux']
    model.tallies = openmc.Tallies([tally])

    model_dir = tmp_path / 'joint_run_m1'
    model_dir.mkdir()
    with openmc.config.patch('chain_file', str(_PROJECT_CHAIN_FILE)):
        with openmc.config.patch('cross_sections', str(_PROJECT_CROSS_SECTIONS)):
            output_path = model.run(
                openmc_exec=str(_METHOD_D_OPENMC_EXEC),
                cwd=str(model_dir),
            )

    with openmc.StatePoint(output_path) as sp:
        sp_tally = sp.tallies[tally.id]
        mean = sp_tally.mean.flatten()  # 2_parents * 2_chain_steps = 4
        # Index: (i_parent, i_chain) → i_parent*2 + i_chain
        # (Co58, 1) = 0; (Co58, 2) = 1; (Co58_m1, 1) = 2; (Co58_m1, 2) = 3.
        assert mean[2] == 0.0, (
            f'(Co58_m1, chain_step=1) bin is nonzero ({mean[2]}); '
            f'Co58_m1 is NOT producible by the '
            f'chain walker from Ni58.'
        )
        assert mean[3] == 0.0, (
            f'(Co58_m1, chain_step=2) bin is nonzero ({mean[3]}).'
        )


# ---------------------------------------------------------------------------
# Deferred-note: deeper depth-2 fixture.
# Same deferral as documented in test_chain_step_assigned.py footer — a
# synthetic Ni58(n,2n)→Ni57→Co57→Fe57 fixture would exercise depth-2
# emplacement; deferred to integration scope. Walker depth-2 logic
# is exercised independently via the imcn_precompute_method_d Bateman
# matrix unit tests and the C++ source review.
# 한국어: 깊이-2 fixture 는 통합 시험으로 연기.
# ---------------------------------------------------------------------------
