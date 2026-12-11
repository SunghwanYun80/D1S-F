"""
openmc.deplete
==============

A depletion front-end tool.
"""

from .nuclide import *
from .chain import *
from .openmc_operator import *
from .coupled_operator import *
from .independent_operator import *
from .microxs import *
from .reaction_rates import *
from .atom_number import *
from .stepresult import *
from .results import *
from .integrators import *
from .transfer_rates import *
from .r2s import *
from . import abc
from . import cram
from . import helpers

# Unified reaction source interface; 통합 반응 원천 인터페이스.
from .d1s import (
    prepare_unified_tallies, prepare_fission_dose_tallies,
    install_method_f_precompute_table, apply_fission_yield_correction,
    FrozenUnifiedFactors, FrozenSourceNormalization, UnifiedBatchScores,
    UnifiedDoseResult, freeze_unified_factors,
    freeze_unified_source_normalization, reduce_unified_batch_scores,
    unified_source_readiness,
)
