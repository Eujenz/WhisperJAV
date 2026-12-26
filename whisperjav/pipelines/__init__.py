"""Package initialization."""

from importlib import import_module

__all__ = ["DecoupledPipeline", "QwenPipeline"]


def __getattr__(name):
    """Load the two pipelines when they are asked for: both pull in PyTorch, which --mode lite does without."""
    modules = {"DecoupledPipeline": "decoupled_pipeline", "QwenPipeline": "qwen_pipeline"}
    if name in modules:
        return getattr(import_module(f"whisperjav.pipelines.{modules[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
