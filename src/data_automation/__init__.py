"""Automated Python data engineering and analytics pipeline package."""

from data_automation.config import PipelineConfig, load_config
from data_automation.pipeline import DataAutomationPipeline, PipelineRunResult

__all__ = [
    "PipelineConfig",
    "load_config",
    "DataAutomationPipeline",
    "PipelineRunResult",
]
__version__ = "1.0.0"
