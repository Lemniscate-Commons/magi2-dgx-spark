"""Communication modules are also importable from the runtime package."""

__all__ = ["cx7_ring", "bench_cx7_magi2_comm"]


def __getattr__(name):
    if name in __all__:
        from importlib import import_module

        return import_module(f"magi2_gb10.runtime.{name}")
    raise AttributeError(name)
