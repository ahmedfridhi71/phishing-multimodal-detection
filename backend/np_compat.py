"""Compatibilité : relire des modèles sauvegardés avec numpy 2.x sous numpy 1.x."""
import importlib
import sys

import numpy as np

if not hasattr(np, "_core"):
    import numpy.core as _nc

    sys.modules["numpy._core"] = _nc
    for _sub in (
        "numeric",
        "multiarray",
        "umath",
        "_multiarray_umath",
        "fromnumeric",
        "numerictypes",
        "_methods",
    ):
        try:
            sys.modules["numpy._core." + _sub] = importlib.import_module("numpy.core." + _sub)
        except Exception:
            pass

import numpy.random._pickle as _np_pickle

_orig_bg_ctor = getattr(_np_pickle, "__bit_generator_ctor")


def _bg_ctor_compat(name="MT19937"):
    if isinstance(name, type):
        return name()
    return _orig_bg_ctor(name)


setattr(_np_pickle, "__bit_generator_ctor", _bg_ctor_compat)