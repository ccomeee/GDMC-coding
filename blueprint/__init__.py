"""Package entry point: the public API of blueprint.blueprint, imported on first use.

Lazy on purpose: ``python -m blueprint.blueprint`` would otherwise import the module once
through this package and then run it again as ``__main__`` (runpy warns about that).
"""

import importlib


def __getattr__(name: str):
    module = importlib.import_module(".blueprint", __name__)
    if name == "__all__" or name in module.__all__:
        return getattr(module, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
