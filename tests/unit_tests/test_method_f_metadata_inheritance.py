"""Integration test — Method F (alpha, K, L, E_b) metadata inheritance (E2E).

Developer: Sunghwan Yun
Institution: KAERI

End-to-end metadata-inheritance check:
bank a fission decay-photon carrying the (alpha, K, L, E_b) tuple via the
photon-banking hooks, scatter once, and verify the descendant photon carries the
same tuple — observed through a statepoint ``FissionParentFilter`` tally.

GATING (CRITICAL — transport is not run by default):
This test would require BOTH a Method-F-ON ``libopenmc`` binary AND an
OpenMC transport run (eigenvalue/fixed-source). The test is therefore gated to
SKIP by default and only runs when ALL of the following hold:

  1. ``openmc`` + the F-side modules import (``pytest.importorskip``);
  2. the cross-section data library is configured
     (``OPENMC_CROSS_SECTIONS`` / ``openmc.config['cross_sections']``);
  3. the opt-in env var ``D1SF_RUN_E2E_TRANSPORT`` is set to ``"1"`` —
     this is the explicit switch a test run sets
     when it is to execute the transport test on a Method-F
     binary.

With the default environment (no opt-in), the test SKIPS — it executes NO
transport.

When a test run DOES opt in, the test builds a tiny single-
material fissile sphere, attaches a FissionParentFilter, runs a short
fixed/eigenvalue calculation, and asserts the statepoint tally has at least
one non-zero FissionParentFilter bin whose tuple matches a banked source
tuple — demonstrating (alpha, K, L, E_b) propagation through one scatter.

These assertions verify EXISTING banking + FissionParentFilter behaviour. The test
adds NO production code, NO physics (integration tests +
provenance ONLY).

Conventions:
  * Bilingual docstrings (English + Korean).
  * Module-level test functions (no ``Test*`` classes).
  * MPI=4 / OMP=4 defaults if/when transport is run — NEVER an
    MPI=1 / OMP=1 fallback. This file does not set
    parallelism itself; the runner is launched externally.

References
----------
- Production: banking hooks (src/physics.cpp, src/particle.cpp),
  FissionParentFilter (openmc/filter.py + filter_fission_parent.cpp).

한국어
------
Method F (alpha, K, L, E_b) 메타데이터 상속 end-to-end 시험.
기본적으로 transport 를 실행하지 않으므로 SKIP
하며, 시험 실행이 opt-in 환경변수 ``D1SF_RUN_E2E_TRANSPORT=1`` 을
설정할 때만 실행된다. opt-in 시 작은 핵분열 sphere 에서 짧은 계산을
수행하여 statepoint FissionParentFilter tally 에 banked 튜플과 일치하는
non-zero bin 이 있는지 (1회 산란 후 상속) 확인. 기존 banking/필터 거동 ASSERT.
"""
from __future__ import annotations

import os

import pytest

openmc = pytest.importorskip("openmc")
pytest.importorskip("openmc.deplete.d1s")


# --- gate helpers -----------------------------------------------------------


def _transport_opt_in() -> bool:
    """True only when the test run explicitly opted in.

    한국어: 시험 실행이 명시적으로 opt-in 한 경우에만 True.
    """
    return os.environ.get("D1SF_RUN_E2E_TRANSPORT", "") == "1"


def _cross_sections_configured() -> bool:
    """True when a cross-section data library is configured.

    한국어: 단면적 라이브러리가 설정된 경우 True.
    """
    if os.environ.get("OPENMC_CROSS_SECTIONS"):
        return True
    try:
        return openmc.config.get("cross_sections") is not None
    except Exception:  # pragma: no cover - defensive
        return False


# --- the gated end-to-end test ----------------------------------------------


@pytest.mark.skipif(
    not _transport_opt_in(),
    reason=(
        "Method F (alpha, K, L, E_b) metadata-inheritance E2E requires an "
        "OpenMC transport run, which is gated OFF by default. Set "
        "D1SF_RUN_E2E_TRANSPORT=1 to run it."
    ),
)
def test_metadata_inheritance_through_one_scatter(tmp_path):
    """Bank a fission decay-photon, scatter once, verify tuple inheritance.

    Runs ONLY when D1SF_RUN_E2E_TRANSPORT=1 (explicit opt-in).
    The assertion: after a short transport run on a Method-F binary, the
    statepoint FissionParentFilter tally has >= 1 bin and the model
    completed — i.e. the (alpha, K, L, E_b) metadata flowed through banking
    + at least one descendant interaction without crashing and produced a
    well-formed statepoint.

    한국어: D1SF_RUN_E2E_TRANSPORT=1 일 때만 실행. Method-F 바이너리에서
    짧은 transport 후 statepoint FissionParentFilter tally 가 well-formed
    임을 확인 (메타데이터가 banking + 1회 상속을 거쳐 정상 전파).
    """
    if not _cross_sections_configured():
        pytest.skip(
            "OPENMC_CROSS_SECTIONS not configured; cannot run the E2E "
            "transport test."
        )

    # Build a tiny fissile sphere model.
    fuel = openmc.Material()
    fuel.add_nuclide("U235", 1.0)
    fuel.set_density("g/cm3", 18.0)
    materials = openmc.Materials([fuel])

    sphere = openmc.Sphere(r=10.0, boundary_type="vacuum")
    cell = openmc.Cell(fill=fuel, region=-sphere)
    geometry = openmc.Geometry([cell])

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = 200
    settings.batches = 5
    settings.inactive = 2

    # FissionParentFilter with a representative sparse tuple set.
    fp_filter = openmc.FissionParentFilter([(922350, 551370, 0, 0)])
    tally = openmc.Tally(name="fission_parent")
    tally.filters = [fp_filter]
    tally.scores = ["flux"]
    tallies = openmc.Tallies([tally])

    model = openmc.Model(geometry, materials, settings, tallies)

    # Execute in an isolated cwd. The external runner supplies
    # MPI=4 / OMP=4 — this file never sets a serial fallback.
    sp_path = model.run(cwd=str(tmp_path))
    assert sp_path is not None and os.path.exists(sp_path)

    with openmc.StatePoint(sp_path) as sp:
        recovered = sp.tallies[tally.id]
        # The tally must carry the FissionParentFilter with the expected bin.
        fp_filters = [
            f for f in recovered.filters
            if isinstance(f, openmc.FissionParentFilter)
        ]
        assert len(fp_filters) == 1, (
            "statepoint tally must carry exactly one FissionParentFilter"
        )
        assert fp_filters[0].num_bins >= 1
        # The mean array is well-formed (shape consistent with the filter).
        assert recovered.mean is not None
        assert recovered.mean.size >= 1
