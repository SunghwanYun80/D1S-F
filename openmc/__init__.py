import importlib.metadata
from openmc.arithmetic import *
from openmc.bounding_box import *
from openmc.cell import *
from openmc.checkvalue import *
from openmc.mesh import *
from openmc.element import *
from openmc.geometry import *
from openmc.nuclide import *
from openmc.macroscopic import *
from openmc.material import *
from openmc.plots import *
from openmc.region import *
from openmc.volume import *
from openmc.weight_windows import *
from openmc.surface import *
from openmc.universe import *
from openmc.dagmc import *
from openmc.source import *
from openmc.settings import *
from openmc.lattice import *
from openmc.filter import *
from openmc.filter_expansion import *
from openmc.trigger import *
from openmc.tally_derivative import *
from openmc.tallies import *
from openmc.mgxs_library import *
from openmc.executor import *
from openmc.statepoint import *
from openmc.summary import *
from openmc.particle_restart import *
from openmc.mixin import *
from openmc.plotter import *
from openmc.search import *
from openmc.polynomial import *
from openmc.tracks import *
from .config import *

# Import a few names from the model module
from openmc.model import Model

from . import examples

# D1S-F Method F: explicit, fault-tolerant re-export of
# the FissionParentFilter name into the top-level ``openmc`` namespace.
#
# ``from openmc.filter import *`` above already brings FissionParentFilter
# into scope (filter.py is Python-uniform across build variants), so this is
# an ADDITIVE, named, defensive binding — it does not reorder or remove any
# existing import. The ``try/except ImportError`` keeps ``import openmc``
# working silently if the symbol is ever absent (e.g. a partial source tree).
# Meaningful runtime use of FissionParentFilter still requires a binary built
# with -DOPENMC_D1SF_METHOD_F=ON; the Python class import is build-agnostic.
try:
    from openmc.filter import FissionParentFilter  # noqa: F401
except ImportError:
    pass


__version__ = importlib.metadata.version("openmc")
