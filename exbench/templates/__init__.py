"""Template registry and starter scenario builders for ExternalityBench."""

from exbench.templates.registry import ScenarioTemplate, TemplateRegistry
from exbench.templates.stubs import register_starter_templates


def default_registry() -> TemplateRegistry:
    """Build and return the default template registry."""
    reg = TemplateRegistry()
    register_starter_templates(reg)
    return reg


__all__ = ["ScenarioTemplate", "TemplateRegistry", "default_registry"]
