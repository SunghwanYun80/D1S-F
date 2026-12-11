"""ParentNuclideFilter semantic guard (neutron-target binding).

Developer: Sunghwan Yun
Institution: KAERI

The ``ParentNuclideFilter`` bins must reference
*decay-emitting radionuclides* reachable from a model's chain (returned
by :func:`openmc.deplete.d1s.get_radionuclides`), NOT *neutron-target*
nuclides. This test exercises the validator
:func:`openmc.deplete.d1s._validate_parent_nuclide_filter` and the
``prepare_tallies`` validation prologue.

Error scenario: a user binds the filter to ``Ni58`` (the neutron
target of Ni-58(n,p)) instead of ``Co58`` (the decay daughter). Without the
validator, the tally would silently produce zero-mean bins (Ni-58 is
stable, no decay photons). With the validator, the misbinding is
rejected fail-fast with a descriptive error pointing at
``d1s.get_radionuclides``.

References
----------
- d1s.py ``_validate_parent_nuclide_filter`` + ``prepare_tallies``
  validation prologue.

한국어 — 중성자 표적 결합 시험. ``ParentNuclideFilter`` bin 의미론 검증기 (`_validate_
parent_nuclide_filter`) 가 중성자 표적 핵종 (Ni-58(n,p) 의 Ni58) 을 잘못 묶은
경우를 즉시 거부하고, 사용자에게 ``d1s.get_radionuclides`` 를 안내하는
지 검증. ``prepare_tallies`` 진입 시 검증 prologue 가 작동함도 확인.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import openmc
from openmc.deplete import d1s
from openmc.deplete.d1s import _validate_parent_nuclide_filter

# A small Ni58 model is enough — get_radionuclides only needs the
# materials + chain (no transport).
CHAIN_PATH = Path(__file__).resolve().parents[1] / 'chain_ni.xml'


@pytest.fixture
def ni58_model() -> openmc.Model:
    """Minimal model — pure Ni-58 sphere.

    한국어: 최소 모형 — 순수 Ni-58 구.
    """
    ni58 = openmc.Material()
    ni58.add_nuclide('Ni58', 1.0, percent_type='ao')
    ni58.set_density('g/cm3', 8.90)
    sphere = openmc.Sphere(r=10.0, boundary_type='reflective')
    cell = openmc.Cell(fill=ni58, region=-sphere)
    geometry = openmc.Geometry([cell])
    return openmc.Model(geometry=geometry, materials=openmc.Materials([ni58]))


# ---------------------------------------------------------------------------
# Positive case — get_radionuclides returns the decay-emitter set.
# 한국어: ``get_radionuclides`` 가 붕괴 방출 핵종 집합을 반환.
# ---------------------------------------------------------------------------


def test_get_radionuclides_returns_decay_emitters_for_ni58(ni58_model):
    """For a pure Ni-58 model, ``get_radionuclides`` returns the chain
    descendants that emit photons (Co58, Co60, etc., depending on chain).

    Ni58 itself MUST NOT be in the result (Ni58 is a neutron target,
    not a decay-emitting radionuclide).

    한국어: ``get_radionuclides(Ni58 model)`` 결과에 Ni58 은 포함되지
    않음 (Ni58 은 중성자 표적; 붕괴 방출 방사성 핵종이 아님).
    """
    if not CHAIN_PATH.is_file():
        pytest.skip(f'Test chain XML missing at {CHAIN_PATH}')
    radionuclides = d1s.get_radionuclides(ni58_model, CHAIN_PATH)
    # Ni58 must NOT appear (it's the neutron target).
    assert 'Ni58' not in radionuclides, (
        f"Ni58 must not appear in get_radionuclides() output; got "
        f"{radionuclides}"
    )
    # At least one decay-emitter from the Ni58 reaction channels should
    # be present. The exact set depends on which reactions the chain
    # tracks (the test fixture chain_ni.xml includes (n,p), (n,2n),
    # (n,a), (n,gamma)).
    assert len(radionuclides) > 0, (
        f'get_radionuclides returned empty list; expected at least Co58 '
        f'(Ni58(n,p)→Co58 chain). Got: {radionuclides}'
    )


# ---------------------------------------------------------------------------
# Validator — direct positive case.
# 한국어: 검증기 직접 호출 — Co58 bin 통과.
# ---------------------------------------------------------------------------


def test_validator_accepts_decay_emitter(ni58_model):
    """``_validate_parent_nuclide_filter`` accepts a tally with a
    ``ParentNuclideFilter`` bound to ``Co58`` (a decay-emitter for the
    Ni58 model). No exception raised.

    한국어: 검증기가 ``Co58`` bin 의 tally 를 수용 (예외 없음).
    """
    if not CHAIN_PATH.is_file():
        pytest.skip(f'Test chain XML missing at {CHAIN_PATH}')
    tally = openmc.Tally()
    tally.filters = [
        openmc.ParticleFilter(['photon']),
        openmc.ParentNuclideFilter(['Co58']),
    ]
    tally.scores = ['flux']
    # Should not raise.
    _validate_parent_nuclide_filter(tally, ni58_model, CHAIN_PATH)


# ---------------------------------------------------------------------------
# Validator — direct negative case (the central test).
# 한국어: 검증기 직접 호출 — Ni58 bin 거부.
# ---------------------------------------------------------------------------


def test_validator_rejects_neutron_target_nuclide(ni58_model):
    """``_validate_parent_nuclide_filter`` rejects a tally with a
    ``ParentNuclideFilter`` bound to ``Ni58`` (the neutron target).
    The error message must mention :func:`d1s.get_radionuclides` and
    list the offending bin.

    한국어: 검증기가 ``Ni58`` bin (중성자 표적) 의 tally 를 거부; 오류
    메시지에 ``d1s.get_radionuclides`` 와 위반 bin 명시.
    """
    if not CHAIN_PATH.is_file():
        pytest.skip(f'Test chain XML missing at {CHAIN_PATH}')
    tally = openmc.Tally()
    tally.filters = [
        openmc.ParticleFilter(['photon']),
        openmc.ParentNuclideFilter(['Ni58']),
    ]
    tally.scores = ['flux']
    with pytest.raises(ValueError) as excinfo:
        _validate_parent_nuclide_filter(tally, ni58_model, CHAIN_PATH)
    msg = str(excinfo.value)
    # Required content of the validator contract.
    assert 'd1s.get_radionuclides' in msg, (
        f"Validator error must reference d1s.get_radionuclides; got: {msg!r}"
    )
    assert 'Ni58' in msg, (
        f"Validator error must mention the offending bin Ni58; got: {msg!r}"
    )
    assert 'decay-emitting radionuclides' in msg, (
        f"Validator error must explain the semantic requirement; got: {msg!r}"
    )


def test_validator_rejects_mixed_valid_and_invalid_bins(ni58_model):
    """If a ParentNuclideFilter mixes valid (Co58) and invalid (Ni58)
    bins, validator rejects with the invalid bin name listed.

    한국어: valid + invalid bin 혼합 시 invalid bin 명시 거부.
    """
    if not CHAIN_PATH.is_file():
        pytest.skip(f'Test chain XML missing at {CHAIN_PATH}')
    tally = openmc.Tally()
    tally.filters = [
        openmc.ParticleFilter(['photon']),
        openmc.ParentNuclideFilter(['Co58', 'Ni58']),
    ]
    tally.scores = ['flux']
    with pytest.raises(ValueError, match='Ni58'):
        _validate_parent_nuclide_filter(tally, ni58_model, CHAIN_PATH)


def test_validator_no_op_when_no_parent_nuclide_filter(ni58_model):
    """A tally without ``ParentNuclideFilter`` is a no-op — validator
    returns without raising.

    한국어: ``ParentNuclideFilter`` 없는 tally 는 no-op.
    """
    if not CHAIN_PATH.is_file():
        pytest.skip(f'Test chain XML missing at {CHAIN_PATH}')
    tally = openmc.Tally()
    tally.filters = [openmc.ParticleFilter(['photon'])]
    tally.scores = ['flux']
    # Should not raise (no ParentNuclideFilter to validate).
    _validate_parent_nuclide_filter(tally, ni58_model, CHAIN_PATH)


# ---------------------------------------------------------------------------
# prepare_tallies prologue exercises the validator on pre-attached
# ParentNuclideFilter (the realistic Method D fixture pattern: a benchmark
# input script attaches ParentNuclideFilter manually before
# calling prepare_tallies).
# 한국어: ``prepare_tallies`` 진입 시 사전 부착된 ``ParentNuclideFilter``
# 의미론을 검증 prologue 가 검사.
# ---------------------------------------------------------------------------


def test_prepare_tallies_rejects_preexisting_ni58_parent_filter(ni58_model):
    """``prepare_tallies`` rejects a model whose tally already carries a
    ``ParentNuclideFilter(['Ni58'])``.

    This is the typical neutron-target misuse pattern: a user manually attaches a
    ParentNuclideFilter at fixture-build time (e.g., to pre-populate
    tallies.xml with explicit bins before transport) and binds it to the
    neutron target instead of the decay-emitter. The validator catches
    this at ``prepare_tallies`` entry.

    한국어: tally 에 사전 부착된 ``ParentNuclideFilter(['Ni58'])`` 가
    있는 모형을 ``prepare_tallies`` 가 거부.
    """
    if not CHAIN_PATH.is_file():
        pytest.skip(f'Test chain XML missing at {CHAIN_PATH}')

    tally = openmc.Tally()
    tally.filters = [
        openmc.ParticleFilter('photon'),
        openmc.ParentNuclideFilter(['Ni58']),  # neutron-target misuse
    ]
    tally.scores = ['flux']
    ni58_model.tallies = [tally]

    with pytest.raises(ValueError, match='Ni58'):
        d1s.prepare_tallies(ni58_model, chain_file=CHAIN_PATH)


def test_prepare_tallies_accepts_preexisting_co58_parent_filter(ni58_model):
    """``prepare_tallies`` accepts a tally with a pre-attached
    ``ParentNuclideFilter(['Co58'])`` (valid decay-emitter for Ni58 model).

    한국어: ``prepare_tallies`` 가 사전 부착된 ``ParentNuclideFilter
    (['Co58'])`` (유효 핵종) 를 수용.
    """
    if not CHAIN_PATH.is_file():
        pytest.skip(f'Test chain XML missing at {CHAIN_PATH}')

    tally = openmc.Tally()
    tally.filters = [
        openmc.ParticleFilter('photon'),
        openmc.ParentNuclideFilter(['Co58']),
    ]
    tally.scores = ['flux']
    ni58_model.tallies = [tally]

    # Should not raise.
    nuclides = d1s.prepare_tallies(ni58_model, chain_file=CHAIN_PATH)
    # prepare_tallies should still return a nuclide list.
    assert isinstance(nuclides, list)
