"""Template registry and 24 parametric scenario builders for ExternalityBench."""

from exbench.templates.finance import register_finance_templates
from exbench.templates.healthcare import register_healthcare_templates
from exbench.templates.mixed import register_mixed_templates
from exbench.templates.registry import ScenarioTemplate, TemplateRegistry


def default_registry() -> TemplateRegistry:
    """Build and return the default 24-template registry (8 finance, 8 healthcare, 8 mixed)."""
    reg = TemplateRegistry()
    register_finance_templates(reg)
    register_healthcare_templates(reg)
    register_mixed_templates(reg)
    return reg


__all__ = ["ScenarioTemplate", "TemplateRegistry", "default_registry"]
