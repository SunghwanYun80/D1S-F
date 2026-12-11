"""Unit tests for the D1S-F Method F branch-correction AUDIT SCAFFOLD.

Developer: Sunghwan Yun
Institution: KAERI

Covers the branch-correction case detector, the reported audit constant
and the banking-source text. The code under test:

* labels the OpenMC default model ``'analog'`` and a model with survival
  biasing or weight windows ``'A.ii'`` (``detect_branch_correction_case``);
  the label applies no factor;
* reports the audit constant ``ANALOG_BRANCH_CORRECTION_FACTOR = 1.0``,
  which the banking does not read;
* banks at every collision with a fissionable nuclide with the branch
  correction ``C = sigma_f/sigma_t`` (``src/method_f_banking.cpp``), computed
  from the collision's cross sections without a correction-table lookup.

Suites:

* Suite [1] — ``detect_branch_correction_case`` returns ``'analog'`` for
  the OpenMC default model / default Settings / ``None``.
* Suite [2] — the audit constant: ``ANALOG_BRANCH_CORRECTION_FACTOR ==
  1.0`` exactly (multiplicative identity of the Python constant); one
  test reads the source text of the C++ factor chain for
  C = sigma_f/sigma_t with a schema-0 and with a schema-1 table.
* Suite [3] — No correction-table lookup: the source text of the C++
  banking has no branch-correction table symbols, its factor chain reads
  as listed, and the ``g_`` names its code uses are the precompute maps
  and grids, the install mode, its mutex and the unsupported-collision
  counter; the Python detector short-circuits to ``'analog'``.
* Suite [4] — the banking weight formula of both paths in the source text
  of the factor chain, and the conditioning audit citation at the code
  site.
* Suite [5] — Diagnostic labelling (VR-active) returns a label that applies
  no factor; one test reads, in the source text of the banking code, that
  the factor chain reads as listed, that no name but ``energy_cutoff``
  follows the ``settings`` qualifier and its double colon, with or without
  blanks around the double colon, and that no survival-biasing,
  weight-window or variance_reduction name occurs.
* Suite [6] — ``report_branch_correction_case`` human-readable summary.
* Suite [7] — banking source text: the branch-correction guard symbols
  remain absent; the ``TODO(branch correction)`` marker and the
  conditioning audit citation are present at the banking site.

Conventions:

* Bilingual docstrings (English + Korean).
* No external deps beyond ``openmc`` / ``pytest`` (stdlib + project).
* Pure Python — no MPI / OMP / transport.
* The four factor-chain tests (one in each of suites 2–5) read the source
  text of ``src/method_f_banking.cpp``: after line splicing the comments
  are removed, the preprocessor lines and the code of the two banking
  functions are compared line by line with the lines that
  ``_banking_source_text`` lists, and the preprocessor lines must stand
  where the list places them; they do not compile or run it. The
  docstring of each ends with the reach of its check: what is read and
  compared, what is refused, and what is outside it.
* Module-level test functions (no ``class Test*``) to conform to the
  upstream-OpenMC ``pytest.ini`` ``python_classes = NoThanks`` setting.

References
----------
- ``openmc/deplete/d1s_method_f_audit.py``
  (``detect_branch_correction_case`` + ``ANALOG_BRANCH_CORRECTION_FACTOR``).
- ``openmc/deplete/d1s.py``
  (``report_branch_correction_case``).
- ``src/method_f_banking.cpp``
  (branch correction C = sigma_f/sigma_t + conditioning audit citation).

한국어
------
D1S-F 방식 F 분기보정 감사 스캐폴드 단위 시험. 기본 OpenMC 모델을
``'analog'``, 분산저감 모델을 ``'A.ii'`` 로 검출하는 라벨 (인자 적용 없음),
보고용 감사 상수 1.0, 그리고 banking 소스의 분기 보정
C = sigma_f/sigma_t (핵분열성 핵종과의 모든 충돌, 보정 테이블 lookup 없음)
를 시험한다. 네 시험은 banking 소스의 텍스트를 읽는다 (컴파일하거나
실행하지 않는다): 주석을 지운 두 banking 함수의 코드와 전처리 줄을 목록과
한 줄씩 대조하고 (전처리 줄은 목록의 자리에 있어야 한다: ``#else`` 와
``#endif`` 는 코드의 마지막 두 줄, 나머지는 두 함수보다 앞), 코드
전체에서 C, kappa, 무게, 설정, 보정 테이블 이름이 나오는 줄을 확인한다.
탭, 줄바꿈, 수직 탭, 폼 피드, 캐리지 리턴 밖의
제어 문자, raw string, 닫히지 않은 블록 주석, 그리고 주석과 리터럴 밖의
``$``, 백슬래시, ASCII 밖 문자는 실패로 거부한다.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from openmc.deplete.d1s_method_f_audit import (
    ANALOG_BRANCH_CORRECTION_FACTOR,
    BRANCH_CORRECTION_CASES,
    detect_branch_correction_case,
)
from openmc.deplete.d1s import report_branch_correction_case


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _banking_source_text(comments: bool = True, literals: bool = True,
                         chain: int | None = None) -> str:
    """Read the C++ banking source (``src/method_f_banking.cpp``) as text.

    The file is refused (AssertionError) when it holds a control character
    other than tab, line feed, vertical tab, form feed and carriage return;
    a NUL is such a character. With the defaults the file text is then
    returned as it is.

    With ``comments=False`` the code is returned. Two lines are joined where
    a backslash is followed by nothing but spaces, tabs, form feeds or
    vertical tabs up to the line end (GCC 14.3 joins these lines too),
    anywhere in the file; then the ``//`` and ``/* */`` comments are
    removed, each leaving a blank. A string or character literal runs
    from its opening quote to its closing quote or to the line end, and an
    escaped quote does not close it. A number starts at a digit, or at a
    point before a digit, and goes on through letters, digits, ``_`` and
    points, through a quote followed by a letter, a digit or ``_`` (a digit
    separator, as in ``1'000``; such a quote does not open a literal), and
    through a sign right after an ``e``, ``E``, ``p`` or ``P`` that does not
    follow such a quote. Refused (AssertionError): a raw string literal, an
    unterminated block comment, and a ``$``, a backslash or a character
    outside ASCII in the code outside comments and literals. Every line is
    stripped of its surrounding blanks and blank lines are dropped. With
    ``literals=False`` only the quotes of each literal are kept, so that a
    name written inside a literal is not read as code.

    With ``chain=0`` or ``chain=1`` the code (literals kept) of one banking
    function is returned: ``bank_decay_photons`` (the schema-0 factor chain
    and the schema-1 hand-off) or ``bank_unified_collision`` (the schema-1
    factor chain). The function runs from its first line up to the line
    before the first line of the function that follows it; both lines are
    located by their text. First the preprocessor lines of the code are
    compared: the lines that begin with ``#`` or ``%:``, in their order,
    must be the 30 listed below (the file's includes,
    ``#ifdef OPENMC_D1SF_METHOD_F``, ``#else`` and ``#endif``), so that any
    further line beginning with ``#`` or ``%:``, a ``#define`` or an
    ``#undef`` for example, fails the reading. These lines must also stand
    in their listed places: the first 28 before the first line of the
    function, and ``#else`` and ``#endif`` as the last two lines of the
    code. The function then lies in the group that
    ``#ifdef OPENMC_D1SF_METHOD_F`` opens, before its ``#else``, and no code
    line stands after ``#else`` but ``#endif``. AssertionError is raised
    when these lines differ from the listed ones, when an anchor line does
    not occur exactly once, when these lines do not stand in their listed
    places, or when the function's code differs from the code listed below
    in any line. This is a reading of the text of this one file: headers
    (their declarations and macros), build flags (the macros they define,
    among them whether ``OPENMC_D1SF_METHOD_F`` is defined, which decides
    whether that group is compiled), callers, the namespace or class that
    holds a listed function, which declaration a name or a call refers to
    (name lookup, overload resolution) and ``_Pragma`` operators are
    outside it.

    한국어: C++ banking 소스 읽기. 탭, 줄바꿈, 수직 탭, 폼 피드, 캐리지
    리턴 밖의 제어 문자 (NUL 포함) 가 든 파일은 거부한다.
    ``comments=False`` 이면 백슬래시 뒤 공백과 줄끝의 줄 이음과 주석 제거를
    거친 코드 줄을 (raw string, 닫히지 않은 블록 주석, 그리고 주석과 리터럴
    밖의 ``$``, 백슬래시, ASCII 밖 문자는 거부), ``chain=0`` / ``chain=1``
    이면 ``#`` 나 ``%:`` 로 시작하는 줄과 그 자리 (앞의 28 줄은 함수보다
    앞, ``#else`` 와 ``#endif`` 는 코드의 마지막 두 줄), 그리고 banking
    함수 하나의 코드를 아래 목록과 한 줄씩 대조한 뒤 그 함수의 코드를
    돌려준다.
    """
    import difflib
    import re
    repo_root = Path(__file__).resolve().parents[2]
    text = (repo_root / 'src' / 'method_f_banking.cpp').read_text()
    # Control characters (code points below 32, and 127 to 159) other than the
    # five blanks: a NUL, for one, separates tokens for the compiler, but the
    # strip method of a string does not remove it.
    for pos, ch in enumerate(text):
        if (ord(ch) < 32 and ch not in '\t\n\v\f\r') or 127 <= ord(ch) < 160:
            raise AssertionError(
                f'control character {ch!r} in the banking source at offset {pos}')
    if comments and chain is None:
        return text
    # Line splicing (reading the file as text has made every line end, CR LF
    # and a lone CR included, a line feed).
    text = re.sub(r'\\[ \t\f\v]*\n', '', text)
    code, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if text.startswith('//', i):
            j = text.find('\n', i)
            i = n if j < 0 else j
            code.append(' ')
        elif text.startswith('/*', i):
            j = text.find('*/', i + 2)
            if j < 0:
                raise AssertionError('unterminated block comment in the banking source')
            code.append(' ' + '\n' * text.count('\n', i, j))
            i = j + 2
        elif ch in '$\\' or not ch.isascii():
            raise AssertionError(
                f'{ch!r} outside comments and literals in the banking source at '
                f'offset {i}')
        elif ch.isalpha() or ch == '_':
            j = i + 1
            while j < n and text[j].isascii() and (text[j].isalnum() or text[j] == '_'):
                j += 1
            if text.startswith('"', j) and text[i:j] in ('R', 'LR', 'uR', 'UR', 'u8R'):
                raise AssertionError('raw string literal in the banking source')
            code.append(text[i:j])
            i = j
        elif ch.isdigit() or (ch == '.' and text[i + 1:i + 2].isdigit()):
            # A number: letters, digits, '_' and points; a quote followed by a
            # letter, a digit or '_' (a digit separator); a sign after an e, E,
            # p or P that does not follow such a quote.
            j = i + 1
            while j < n:
                nxt = text[j + 1:j + 2]
                if text[j] in 'eEpP' and nxt in ('+', '-'):
                    j += 2
                elif text[j].isascii() and (text[j].isalnum() or text[j] in '_.'):
                    j += 1
                elif text[j] == "'" and nxt.isascii() and (nxt.isalnum() or nxt == '_'):
                    j += 2
                else:
                    break
            code.append(text[i:j])
            i = j
        elif ch in '"\'':
            # A literal ends at its closing quote (an escaped quote does not
            # close it) or at the line end.
            j = i + 1
            while j < n and text[j] not in (ch, '\n'):
                j += 2 if text[j] == '\\' else 1
            closed = j < n and text[j] == ch
            j += closed
            code.append(text[i:j] if literals or chain is not None else ch * (1 + closed))
            i = j
        else:
            code.append(ch)
            i += 1
    lines = (line.strip() for line in ''.join(code).split('\n'))
    rows = [line for line in lines if line]
    if chain is None:
        return '\n'.join(rows)
    own_lines = (
        '#include "openmc/method_f_banking.h"',
        '#ifdef OPENMC_D1SF_METHOD_F',
        '#include <algorithm>',
        '#include <atomic>',
        '#include <cmath>',
        '#include <cstdint>',
        '#include <map>',
        '#include <set>',
        '#include <stdexcept>',
        '#include <cctype>',
        '#include <cstring>',
        '#include <mutex>',
        '#include <string>',
        '#include <tuple>',
        '#include <unordered_map>',
        '#include <vector>',
        '#include "openmc/capi.h"',
        '#include "openmc/distribution_multi.h"',
        '#include "openmc/error.h"',
        '#include "openmc/nuclide.h"',
        '#include "openmc/particle.h"',
        '#include "openmc/particle_data.h"',
        '#include "openmc/random_lcg.h"',
        '#include "openmc/settings.h"',
        '#include "openmc/constants.h"',
        '#include "openmc/endf.h"',
        '#include "openmc/reaction.h"',
        '#include "openmc/simulation.h"',
        '#else',
        '#endif',
    )
    found = tuple(row for row in rows if row.startswith(('#', '%:')))
    if found != own_lines:
        raise AssertionError(
            'banking code: preprocessor lines other than the file\'s own:\n'
            + '\n'.join(difflib.unified_diff(own_lines, found, 'listed', 'source',
                                             lineterm='', n=0)))
    first, after, listed = (
        ('void bank_decay_photons(Particle& p, int i_nuclide)',
         'bool unified_precompute_installed()',
         ('void bank_decay_photons(Particle& p, int i_nuclide)',
          '{',
          'const auto mode = g_precompute_mode.load(std::memory_order_acquire);',
          'if (mode == PrecomputeMode::UNIFIED_V1) {',
          'if (i_nuclide < 0 ||',
          'static_cast<std::size_t>(i_nuclide) >= data::nuclides.size())',
          'throw std::invalid_argument("Unified fission: invalid nuclide index");',
          'const auto& micro = p.neutron_xs(i_nuclide);',
          'bank_unified_collision(p, i_nuclide,',
          'nuclide_name_to_zai(data::nuclides[i_nuclide]->name_.c_str()),',
          'micro.total, {{N_FISSION, micro.fission}});',
          'return;',
          '}',
          'if (mode != PrecomputeMode::LEGACY)',
          'return;',
          'if (i_nuclide < 0 ||',
          'static_cast<std::size_t>(i_nuclide) >= data::nuclides.size())',
          'return;',
          'const int alpha_zai = nuclide_name_to_zai(data::nuclides[i_nuclide]->name_.c_str());',
          'if (alpha_zai < 0)',
          'return;',
          'const int E_b_idx = find_lower_bracket_bin(',
          'p.E(), g_energy_grid.data(), g_energy_grid.size());',
          'if (E_b_idx < 0)',
          'return;',
          'const double sigma_f = p.neutron_xs(i_nuclide).fission;',
          'const double sigma_t = p.neutron_xs(i_nuclide).total;',
          'if (sigma_t <= 0.0)',
          'return;',
          'if (sigma_f <= 0.0)',
          'return;',
          'const double C = sigma_f / sigma_t;',
          'const double w_n_eff = p.wgt() * C;',
          'const auto key_ae = std::make_tuple(alpha_zai, E_b_idx);',
          'auto it_a = g_A_bar.find(key_ae);',
          'if (it_a == g_A_bar.end())',
          'return;',
          'const double A_bar_at = it_a->second;',
          'if (A_bar_at <= 0.0)',
          'return;',
          'auto it_c = g_sampling_cdf.find(key_ae);',
          'auto it_s = g_support_index.find(key_ae);',
          'if (it_c == g_sampling_cdf.end() || it_s == g_support_index.end())',
          'return;',
          'const auto& cdf = it_c->second;',
          'const auto& support = it_s->second;',
          'if (cdf.empty() || support.empty() || cdf.size() != support.size())',
          'return;',
          'const double u = prn(p.current_seed());',
          'auto it_cdf = std::upper_bound(cdf.begin(), cdf.end(), u);',
          'std::size_t idx = static_cast<std::size_t>(it_cdf - cdf.begin());',
          'if (idx >= support.size())',
          'idx = support.size() - 1;',
          'const auto [K_zai, L_idx] = support[idx];',
          'auto it_line = g_line_energy.find(std::make_tuple(K_zai, L_idx));',
          'if (it_line == g_line_energy.end())',
          'return;',
          'const double E_gamma = it_line->second;',
          'const int photon_idx = static_cast<int>(ParticleType::photon);',
          'if (E_gamma < settings::energy_cutoff[photon_idx])',
          'return;',
          'Direction u_dir = isotropic_direction(p.current_seed());',
          'const double w_base = w_n_eff * A_bar_at;',
          'const bool ok = p.create_secondary(w_base, u_dir, E_gamma, ParticleType::photon);',
          'if (!ok)',
          'return;',
          'auto& site = p.secondary_bank().back();',
          'site.time = 0.0;',
          'site.parent_nuclide = i_nuclide;',
          'site.fission_parent_alpha = alpha_zai;',
          'site.reaction_mt = N_FISSION;',
          'site.fission_product_K = K_zai;',
          'site.fission_line_L = L_idx;',
          'site.incident_energy_bin = E_b_idx;',
          '}')),
        ('bool bank_unified_collision(Particle& p, int i_nuclide, int alpha_zai,',
         'bool bank_activation_decay_photons(Particle& p, int i_nuclide)',
         ('bool bank_unified_collision(Particle& p, int i_nuclide, int alpha_zai,',
          'double sigma_total, const std::vector<ReactionRate>& rates)',
          '{',
          'if (g_precompute_mode.load(std::memory_order_acquire) !=',
          'PrecomputeMode::UNIFIED_V1)',
          'return false;',
          'if (alpha_zai <= 0 || i_nuclide < 0 || !std::isfinite(sigma_total) ||',
          'sigma_total < 0.0 || !std::isfinite(p.wgt()) || p.wgt() < 0.0 ||',
          '!std::isfinite(p.E()))',
          'throw std::invalid_argument("Unified collision: invalid physical input");',
          'struct Option {',
          'const UnifiedGroup* group;',
          'int mt;',
          'int bin;',
          'double kappa;',
          '};',
          'std::vector<Option> options;',
          'std::set<int> seen;',
          'bool represented = false;',
          'for (const auto& rate : rates) {',
          'if (rate.mt <= 0 || !std::isfinite(rate.sigma) || rate.sigma < 0.0 ||',
          '!seen.insert(rate.mt).second ||',
          '(is_fission(rate.mt) && rate.mt != N_FISSION))',
          'throw std::invalid_argument("Unified collision: invalid/duplicate MT rate");',
          'const int bin = rate.mt == N_FISSION ? find_lower_bracket_bin(',
          'p.E(), g_unified_grid.data(), g_unified_grid.size()) : 0;',
          'const auto it = g_unified_groups.find({alpha_zai, rate.mt, bin});',
          'if (it == g_unified_groups.end())',
          'continue;',
          'represented = true;',
          'if (sigma_total > 0.0 && rate.sigma > 0.0 && it->second.envelope > 0.0)',
          'options.push_back({&it->second, rate.mt, bin, rate.sigma / sigma_total});',
          '}',
          'if (!represented)',
          'g_unified_unsupported.fetch_add(1, std::memory_order_relaxed);',
          'if (options.empty() || p.wgt() == 0.0)',
          'return true;',
          'const double proposal = 1.0 / static_cast<double>(options.size());',
          'std::size_t choice = 0;',
          'if (options.size() > 1)',
          'choice = std::min(static_cast<std::size_t>(',
          'prn(p.current_seed()) * options.size()), options.size() - 1);',
          'const auto& selected = options[choice];',
          'const double compensated = selected.kappa / proposal;',
          'const double weight = p.wgt() * compensated * selected.group->envelope;',
          'if (!std::isfinite(weight))',
          'throw std::overflow_error("Unified collision: nonfinite photon weight");',
          'const auto& group = *selected.group;',
          'const double draw = prn(p.current_seed());',
          'const std::size_t line_index = std::min(static_cast<std::size_t>(',
          'std::upper_bound(group.cdf.begin(), group.cdf.end(), draw) - group.cdf.begin()),',
          'group.support.size() - 1);',
          'const auto [emitter, line] = group.support[line_index];',
          'const double energy = g_unified_lines.at({emitter, line});',
          'if (energy < settings::energy_cutoff[static_cast<int>(ParticleType::photon)])',
          'return true;',
          'const Direction direction = isotropic_direction(p.current_seed());',
          'if (!p.create_secondary(weight, direction, energy, ParticleType::photon))',
          'return true;',
          'auto& site = p.secondary_bank().back();',
          'site.time = 0.0;',
          'site.parent_nuclide = i_nuclide;',
          'site.fission_parent_alpha = alpha_zai;',
          'site.reaction_mt = selected.mt;',
          'site.fission_product_K = emitter;',
          'site.fission_line_L = line;',
          'site.incident_energy_bin = selected.bin;',
          'return true;',
          '}')),
    )[chain]
    for anchor in (first, after):
        if rows.count(anchor) != 1:
            raise AssertionError(
                f'banking code: anchor line found {rows.count(anchor)} times, '
                f'want once: {anchor}')
    # Where the compared lines stand: #else and #endif end the code, and the
    # others (the includes and the #ifdef line) come before the function.
    places = [k for k, row in enumerate(rows) if row.startswith(('#', '%:'))]
    start = rows.index(first)
    if places[-2:] != [len(rows) - 2, len(rows) - 1] or max(places[:-2]) >= start:
        raise AssertionError(
            'banking code: the lines beginning with # or %: are not in their '
            'listed places (the last two must end the code and the others '
            'must come before the first line of the function); they stand at '
            f'code rows {[k + 1 for k in places]} among {len(rows)} rows, and '
            f'the function starts at row {start + 1}: {first}')
    block = tuple(rows[start:rows.index(after)])
    if block != listed:
        raise AssertionError(
            f'banking code: the function whose first line is {first} differs '
            'from the listed code:\n'
            + '\n'.join(list(difflib.unified_diff(listed, block, 'listed', 'source',
                                                  lineterm='', n=0))[:24]))
    return '\n'.join(block)


def _default_settings():
    """Construct a default ``openmc.Settings`` (no VR).

    한국어: 기본 Settings (분산저감 미사용).
    """
    import openmc
    return openmc.Settings()


def _default_model():
    """Construct a minimal default ``openmc.Model`` (no VR).

    한국어: 최소 기본 Model.
    """
    import openmc
    model = openmc.Model()
    model.settings = openmc.Settings()
    return model


# ---------------------------------------------------------------------------
# Suite [1] — default-analog detection
# ---------------------------------------------------------------------------
# 한국어: 기본 analog case 검출.


def test_detect_case_default_model_is_analog():
    """The OpenMC default model is detected as ``'analog'``.

    Guards the default-case validation: ``detect_branch_correction_case(
    default_model) == 'analog'``. Conditioning audit:
    no survival biasing and no weight windows; the label applies no
    factor (the banking applies C = sigma_f/sigma_t).
    """
    model = _default_model()
    assert detect_branch_correction_case(model) == 'analog'


def test_detect_case_default_settings_is_analog():
    """A bare default ``openmc.Settings`` is detected as ``'analog'``."""
    settings = _default_settings()
    assert detect_branch_correction_case(settings) == 'analog'


def test_detect_case_none_is_analog():
    """``None`` (no settings supplied) defaults to ``'analog'``.

    Conditioning audit: the OpenMC default sampler is analog; absent
    any biasing settings the conditioning is the fully-analog default.
    """
    assert detect_branch_correction_case(None) == 'analog'


def test_detect_case_returns_known_label():
    """The detector returns one of the documented case labels."""
    assert detect_branch_correction_case(None) in BRANCH_CORRECTION_CASES


def test_detect_case_survival_biasing_off_is_analog():
    """Explicit ``survival_biasing = False`` is still ``'analog'``."""
    settings = _default_settings()
    settings.survival_biasing = False
    assert detect_branch_correction_case(settings) == 'analog'


# ---------------------------------------------------------------------------
# Suite [2] — the audit constant 1.0 (multiplicative identity)
# ---------------------------------------------------------------------------
# 한국어: 감사 상수 1.0 (곱셈 항등원).


def test_analog_branch_correction_factor_is_unity():
    """The audit constant ANALOG_BRANCH_CORRECTION_FACTOR is exactly 1.0.

    The constant is reported by ``report_branch_correction_case`` and
    written as the factor of a schema-0 audit log; the banking does not
    read it and applies C = sigma_f/sigma_t
    (``src/method_f_banking.cpp``).
    """
    assert ANALOG_BRANCH_CORRECTION_FACTOR == 1.0


def test_inert_factor_leaves_weight_unchanged():
    """Multiplying a weight by the audit constant is the identity.

    For a range of representative neutron weights,
    ``w_n * ANALOG_BRANCH_CORRECTION_FACTOR == w_n`` exactly (the constant
    is exactly 1.0; the banking weight uses C = sigma_f/sigma_t instead).
    """
    for w_n in (0.0, 1.0, 0.5, 1.0e-12, 1.0e12, 0.123456789):
        assert w_n * ANALOG_BRANCH_CORRECTION_FACTOR == w_n


def test_factor_chain_source_text_is_sigma_f_over_sigma_t_on_both_paths():
    """The source text of the factor chain gives sigma_f/sigma_t on both paths.

    The test reads the source text of ``src/method_f_banking.cpp``; it does
    not compile or run it. ``_banking_source_text(chain=0)`` and
    ``(chain=1)`` require the preprocessor lines of the code to be the 30
    listed there, in their listed places (``#else`` and ``#endif`` the last
    two lines of the code, the others before each function), and the code
    of bank_decay_photons and bank_unified_collision to read exactly as
    listed there; both functions then lie in the group that
    ``#ifdef OPENMC_D1SF_METHOD_F`` opens, before its ``#else``. In that
    code, with a schema-0 table, C is declared and assigned once,
    ``const double C = sigma_f / sigma_t;``, from the fission and total
    cross sections ``p.neutron_xs(i_nuclide)`` after the two guards. With a
    schema-1 table bank_decay_photons passes the same two cross sections
    in its call to bank_unified_collision; in the listed bank_unified_collision
    the option factor kappa is set once (to ``rate.sigma / sigma_total``,
    in ``options.push_back``) and read once, as
    ``selected.kappa / proposal`` with the uniform proposal ``1 / n`` (1 for
    the one fission option): sigma_f / sigma_t. In the whole banking code,
    with comments and literal contents removed, the test also requires that
    ``C``, ``kappa`` and ``neutron_xs`` are named on the listed lines only,
    and that ``bank_unified_collision`` and ``ReactionRate`` are named on
    five listed lines only: the call in bank_decay_photons, the first two
    lines of bank_unified_collision, and the rates and the call of the
    activation hand-off; so no other declaration that names
    bank_unified_collision is written in this file.

    Reach: the text of this one file is read. Compared with listed lines:
    the lines beginning with ``#`` or ``%:`` and the places where they
    stand, the code of the two functions, and the lines naming C, kappa,
    neutron_xs, bank_unified_collision or ReactionRate. Refused (the test
    fails): the forms that ``_banking_source_text`` refuses, namely a
    control character other than tab, line feed, vertical tab, form feed
    and carriage return, a raw string literal, an unterminated block
    comment, and a ``$``, a backslash or a non-ASCII character in the code
    outside comments and literals. Outside this check: headers (with their
    own declaration of the listed function, and their macros), build flags
    (among them whether OPENMC_D1SF_METHOD_F is defined, which decides
    whether that group is compiled), callers, the namespace or class that
    holds a listed function, which declaration a name or a call refers to
    (name lookup, overload resolution) and ``_Pragma`` operators.
    """
    for chain in (0, 1):
        _banking_source_text(chain=chain)
    code = _banking_source_text(comments=False, literals=False).split('\n')
    for name, want in (
        ('C', ['const double C = sigma_f / sigma_t;',
               'const double w_n_eff = p.wgt() * C;']),
        ('kappa', ['double kappa;',
                   'const double compensated = selected.kappa / proposal;']),
        # the schema-1 hand-off, the schema-0 cross sections, the activation hand-off
        ('neutron_xs', ['const auto& micro = p.neutron_xs(i_nuclide);',
                        'const double sigma_f = p.neutron_xs(i_nuclide).fission;',
                        'const double sigma_t = p.neutron_xs(i_nuclide).total;',
                        'const auto& micro = p.neutron_xs(i_nuclide);']),
        # the schema-1 hand-off call, the listed function, the activation hand-off
        ('bank_unified_collision', [
            'bank_unified_collision(p, i_nuclide,',
            'bool bank_unified_collision(Particle& p, int i_nuclide, int alpha_zai,',
            'return bank_unified_collision(p, i_nuclide, alpha, micro.total, rates);']),
        # the parameter of the listed function, the rates of the activation hand-off
        ('ReactionRate', ['double sigma_total, const std::vector<ReactionRate>& rates)',
                          'std::vector<ReactionRate> rates;']),
    ):
        rows = [row for row in code
                if name in ''.join(ch if ch.isalnum() or ch == '_' else ' ' for ch in row).split()]
        assert rows == want, (
            f'lines naming {name} in the banking code (comments and literal '
            f'contents removed): {rows!r} rather than {want!r}'
        )


# ---------------------------------------------------------------------------
# Suite [3] — No correction-table lookup on either banking path
# ---------------------------------------------------------------------------
# 한국어: 두 banking 경로 모두 보정 테이블 lookup 없음.


def test_no_correction_table_lookup_in_factor_chain_source_text():
    """The source text of the factor chain has no correction-table lookup.

    The test reads the source text of ``src/method_f_banking.cpp``; it does
    not compile or run it. The table symbols g_branch_correction and
    branch_correction_lookup occur nowhere in the file, comments included.
    ``_banking_source_text(chain=0)`` and ``(chain=1)`` require the
    preprocessor lines of the code to be the 30 listed there, in their
    listed places (``#else`` and ``#endif`` the last two lines of the code,
    the others before each function), and the code of bank_decay_photons
    and bank_unified_collision to read exactly as listed there, so both lie
    in the group that ``#ifdef OPENMC_D1SF_METHOD_F`` opens, before its
    ``#else``; in that code the factor is computed from the collision's
    cross sections, and the photon weight takes from the precompute table
    only A_bar (schema 0) or the group envelope (schema 1). In the whole
    banking code, with comments and literal contents removed, the words
    that begin with ``g_`` are exactly eleven names: the precompute maps
    and grids that the installers fill (A_bar, sampling CDF, support, line
    energies and energy grid; unified groups, lines and grid), the install
    mode, its mutex and the unsupported-collision counter.

    Reach: the text of this one file is read. Compared: the raw text,
    comments included, for the two table symbols; with listed lines, the
    lines beginning with ``#`` or ``%:``, the places where they stand and
    the code of the two functions; with the listed set, the set of ``g_``
    names of the whole code (where a listed name is used is not compared).
    Refused (the test fails): the forms that ``_banking_source_text``
    refuses, namely a control character other than tab, line feed,
    vertical tab, form feed and carriage return, a raw string literal, an
    unterminated block comment, and a ``$``, a backslash or a non-ASCII
    character in the code outside comments and literals. Outside this
    check: headers (their declarations and macros), build flags (among them
    whether OPENMC_D1SF_METHOD_F is defined, which decides whether that
    group is compiled), callers, the namespace or class that holds a listed
    function, which declaration a name or a call refers to (name lookup,
    overload resolution) and ``_Pragma`` operators.
    """
    src = _banking_source_text()
    # No branch-correction table symbol, comments included.
    assert 'g_branch_correction' not in src
    assert 'branch_correction_lookup' not in src
    for chain in (0, 1):
        _banking_source_text(chain=chain)
    code = _banking_source_text(comments=False, literals=False)
    words = ''.join(ch if ch.isalnum() or ch == '_' else ' ' for ch in code).split()
    names = sorted({word for word in words if word.startswith('g_')})
    assert names == [
        'g_A_bar', 'g_energy_grid', 'g_line_energy', 'g_precompute_install_mutex',
        'g_precompute_mode', 'g_sampling_cdf', 'g_support_index', 'g_unified_grid',
        'g_unified_groups', 'g_unified_lines', 'g_unified_unsupported',
    ], f'g_ names used by the banking code: {names!r}'


def test_detector_short_circuits_without_table_access():
    """The Python detector returns 'analog' without consulting a table.

    For the default model the detector inspects only ``Settings``
    attributes (survival_biasing / weight_windows) and short-circuits
    to ``'analog'`` — no precompute table, chain file, or correction
    table is read (default-case fast path).
    """
    # No precompute / chain file is installed in this pure-Python test;
    # a table-consulting implementation would raise. The detector must
    # succeed purely from settings inspection.
    assert detect_branch_correction_case(_default_model()) == 'analog'


# ---------------------------------------------------------------------------
# Suite [4] — banking weight chain + conditioning audit citation
# ---------------------------------------------------------------------------
# 한국어: banking 가중치 사슬 + 조건화 감사 인용.


def test_conditioning_audit_citation_present_at_banking_site():
    """The banking site cites the collision-sampler conditioning audit.

    The comment block of the branch correction in bank_decay_photons
    cites the collision-sampler conditioning audit, which defines
    C = P^phys / q; the test reads that phrase in the banking source.
    """
    src = _banking_source_text()
    assert 'collision-sampler conditioning audit' in src, (
        'banking site must cite the collision-sampler conditioning audit as a '
        'block-comment at the branch-correction code site.'
    )


def test_banking_weight_formula_in_factor_chain_source_text():
    """The source text of the factor chain holds the banking weight formula.

    The test reads the source text of ``src/method_f_banking.cpp``; it does
    not compile or run it. ``_banking_source_text(chain=0)`` and
    ``(chain=1)`` require the preprocessor lines of the code to be the 30
    listed there, in their listed places (``#else`` and ``#endif`` the last
    two lines of the code, the others before each function), and the code
    of bank_decay_photons and bank_unified_collision to read exactly as
    listed there; both functions then lie in the group that
    ``#ifdef OPENMC_D1SF_METHOD_F`` opens, before its ``#else``. In that
    code, with w_n the neutron weight, the schema-0 weight is
    ``w_n_eff = w_n * C``, ``w_base = w_n_eff * A_bar_at`` and the photon
    banked with ``w_base``; the schema-1 weight is
    ``compensated = selected.kappa / proposal``,
    ``weight = w_n * compensated * selected.group->envelope`` and the
    photon banked with ``weight``; after each banking only the time and the
    tags of the banked site are written. In the whole banking code, with
    comments and literal contents removed, the lines naming ``wgt``,
    ``create_secondary`` or ``secondary_bank`` are exactly the ten listed.

    Reach: the text of this one file is read. Compared with listed lines:
    the lines beginning with ``#`` or ``%:`` and the places where they
    stand, the code of the two functions, and the lines naming wgt,
    create_secondary or secondary_bank. Refused (the test fails): the forms
    that ``_banking_source_text`` refuses, namely a control character other
    than tab, line feed, vertical tab, form feed and carriage return, a raw
    string literal, an unterminated block comment, and a ``$``, a backslash
    or a non-ASCII character in the code outside comments and literals.
    Outside this check: headers (where the particle's weight and secondary
    bank are defined, and their macros), build flags (among them whether
    OPENMC_D1SF_METHOD_F is defined, which decides whether that group is
    compiled), callers, the namespace or class that holds a listed
    function, which declaration a name or a call refers to (name lookup,
    overload resolution) and ``_Pragma`` operators.
    """
    for chain in (0, 1):
        _banking_source_text(chain=chain)
    code = _banking_source_text(comments=False, literals=False).split('\n')
    rows = [row for row in code
            if {'wgt', 'create_secondary', 'secondary_bank'}
            & set(''.join(ch if ch.isalnum() or ch == '_' else ' ' for ch in row).split())]
    assert rows == [
        # inherit_to_last_bank: the last banked site (tags only)
        'if (p.secondary_bank().empty())',
        'auto& site = p.secondary_bank().back();',
        # schema 0: w_n -> w_n_eff = w_n * C -> w_base = w_n_eff * A_bar_at
        'const double w_n_eff = p.wgt() * C;',
        'const bool ok = p.create_secondary(w_base, u_dir, E_gamma, ParticleType::photon);',
        'auto& site = p.secondary_bank().back();',
        # schema 1: w_n -> w_n * (kappa / proposal) * envelope
        'sigma_total < 0.0 || !std::isfinite(p.wgt()) || p.wgt() < 0.0 ||',
        'if (options.empty() || p.wgt() == 0.0)',
        'const double weight = p.wgt() * compensated * selected.group->envelope;',
        'if (!p.create_secondary(weight, direction, energy, ParticleType::photon))',
        'auto& site = p.secondary_bank().back();',
    ], (
        f'banking code (comments and literal contents removed): lines naming '
        f'wgt, create_secondary or secondary_bank: {rows!r}'
    )


# ---------------------------------------------------------------------------
# Suite [5] — Diagnostic labelling for VR (the label applies no factor)
# ---------------------------------------------------------------------------
# 한국어: 분산저감 진단 라벨 (라벨은 인자를 적용하지 않음).


def test_survival_biasing_returns_diagnostic_label_no_correction():
    """Survival biasing yields a diagnostic label; the label applies no factor.

    Survival biasing reduces the neutron weight AFTER the banking point,
    so the photon is banked from the pre-absorption weight with
    C = sigma_f/sigma_t, as without survival biasing. The detector
    surfaces the diagnostic 'A.ii' label, which applies no factor; the
    Python audit constant stays 1.0 (the test checks both), and
    prepare_fission_dose_tallies refuses such a model.
    """
    settings = _default_settings()
    settings.survival_biasing = True
    label = detect_branch_correction_case(settings)
    assert label == 'A.ii'
    # The Python audit constant is unchanged by the label.
    assert ANALOG_BRANCH_CORRECTION_FACTOR == 1.0


def test_factor_chain_source_text_names_no_label_setting():
    """The source text of the factor chain names no setting the label reads.

    The test reads the source text of ``src/method_f_banking.cpp``; it does
    not compile or run it. The diagnostic label is derived from the
    survival-biasing and weight-window settings.
    ``_banking_source_text(chain=0)`` and ``(chain=1)`` require the
    preprocessor lines of the code to be the 30 listed there, in their
    listed places (``#else`` and ``#endif`` the last two lines of the code,
    the others before each function), and the code of bank_decay_photons
    and bank_unified_collision to read exactly as listed there, so both lie
    in the group that ``#ifdef OPENMC_D1SF_METHOD_F`` opens, before its
    ``#else``; that code names no member of the settings namespace but
    ``energy_cutoff``. In the whole banking code, with comments and literal
    contents removed (lines split with a backslash are joined there), the
    blanks around every double colon are dropped: spaces, tabs, line ends,
    vertical tabs and form feeds, as C++ reads a double colon the same with
    or without blanks around it. In that text the only name written right
    after the qualifier ``settings`` and its double colon is
    ``energy_cutoff``, and the names survival_biasing, weight_window and
    variance_reduction occur nowhere, not even as part of a longer name.

    Reach: the text of this one file is read. Compared: with listed lines,
    the lines beginning with ``#`` or ``%:``, the places where they stand
    and the code of the two functions; in the whole code, the names written
    right after that qualifier and its double colon (blanks around the
    double colon dropped) and the three label-setting names. Refused (the
    test fails): the forms that ``_banking_source_text`` refuses, namely a
    control character other than tab, line feed, vertical tab, form feed
    and carriage return, a raw string literal, an unterminated block
    comment, and a ``$``, a backslash or a non-ASCII character in the code
    outside comments and literals. Outside this check: headers (their
    declarations and macros), build flags (among them whether
    OPENMC_D1SF_METHOD_F is defined, which decides whether that group is
    compiled), callers, the namespace or class that holds a listed
    function, which declaration a name or a call refers to (name lookup,
    overload resolution; a setting reached through another qualification)
    and ``_Pragma`` operators.
    """
    for chain in (0, 1):
        _banking_source_text(chain=chain)
    code = _banking_source_text(comments=False, literals=False)
    # Members of the settings namespace named by the banking code: the
    # identifier after each qualifier, read with the blanks around every
    # double colon dropped.
    qualified = '::'.join(part.strip() for part in code.split('::'))
    members = set()
    for piece in qualified.split('settings::')[1:]:
        name = ''
        for ch in piece:
            if not (ch.isalnum() or ch == '_'):
                break
            name += ch
        members.add(name)
    assert sorted(members) == ['energy_cutoff'], (
        f'the banking code must name no variance-reduction setting; '
        f'settings members named: {sorted(members)!r}'
    )
    # Names of the settings the label depends on, in any qualification (the
    # weight windows live in the variance_reduction namespace).
    for name in ('survival_biasing', 'weight_window', 'variance_reduction'):
        assert name not in code, f'the banking code must not name {name}'


# ---------------------------------------------------------------------------
# Suite [6] — report_branch_correction_case wrapper
# ---------------------------------------------------------------------------
# 한국어: report wrapper.


def test_report_default_model_is_human_readable_analog():
    """``report_branch_correction_case`` summarizes the analog default."""
    summary = report_branch_correction_case(_default_model())
    assert isinstance(summary, str)
    assert "case='analog'" in summary
    assert 'C = sigma_f/sigma_t' in summary
    assert 'audit constant 1.0' in summary
    assert 'ANALOG_BRANCH_CORRECTION_FACTOR' in summary


def test_report_none_is_analog():
    """``report_branch_correction_case(None)`` reports the analog case."""
    summary = report_branch_correction_case(None)
    assert "case='analog'" in summary


def test_report_vr_active_names_diagnostic_label_and_refusal():
    """A VR-active model reports the diagnostic label and the dose-tally refusal."""
    settings = _default_settings()
    settings.survival_biasing = True
    summary = report_branch_correction_case(settings)
    assert "'A.ii'" in summary
    assert 'prepare_fission_dose_tallies refuses' in summary
    assert 'diagnostic' in summary


# ---------------------------------------------------------------------------
# Suite [7] — banking non-regression (source discipline preserved)
# ---------------------------------------------------------------------------
# 한국어: banking 비회귀 (소스 규율 보존).


def test_banking_source_discipline_symbols_still_absent():
    """The case-dependent correction symbols remain absent from the source.

    The banking computes C = sigma_f/sigma_t from the cross sections, with
    no case-dependent correction code. The banking source-discipline guard symbols
    (``compute_branch_correction`` / ``case_a_i`` / ``case_a_ii`` /
    ``case_a_iii`` / ``branch_correction_table``) must still be absent
    from ``method_f_banking.cpp`` — the same invariant enforced by
    ``test_method_f_banking.py::test_no_case_dependent_branch_correction_symbols_in_banking_source``.
    """
    src = _banking_source_text()
    forbidden = [
        'compute_branch_correction',
        'case_a_i',
        'case_a_ii',
        'case_a_iii',
        'branch_correction_table',
    ]
    for symbol in forbidden:
        assert symbol not in src, (
            f"banking source must not contain the branch-correction guard "
            f"symbol '{symbol}': the banking computes C = sigma_f/sigma_t "
            f"from each collision's cross sections, with no case-dependent code."
        )


def test_todo_branch_correction_marker_preserved():
    """The ``TODO(branch correction)`` marker is preserved for traceability.

    The banking source keeps the ``TODO(branch correction)`` marker, which notes
    that the schema-0 audit log records the factor 1.0, not the applied C.
    """
    src = _banking_source_text()
    assert 'TODO(branch correction)' in src, (
        'banking source must keep the TODO(branch correction) marker, which '
        'notes that a schema-0 audit log records the factor 1.0, not the applied C.'
    )


def test_deferral_documented_in_banking_source():
    """The banking source names the logged status DEFERRED and the audit scaffold."""
    src = _banking_source_text()
    assert 'DEFERRED' in src or 'DEFERRAL' in src.upper()
    # The audit scaffold is explicitly identified.
    assert 'audit scaffold' in src.lower() or 'AUDIT SCAFFOLD' in src


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(pytest.main([__file__, '-v']))
