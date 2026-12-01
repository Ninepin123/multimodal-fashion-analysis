"""mmfashion: multimodal (image + text + tabular) analysis of a fashion catalogue.

The package exposes one runnable module per pipeline step (``python -m
mmfashion.<step> --config configs/<name>.yaml``) and an orchestrator
(:mod:`mmfashion.pipeline`) that runs every step end to end.
"""

from mmfashion.config import Config, ConfigError, load_config

__version__ = "0.1.0"

__all__ = ["Config", "ConfigError", "load_config", "__version__"]
