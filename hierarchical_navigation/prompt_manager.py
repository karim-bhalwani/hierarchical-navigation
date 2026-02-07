"""Prompt Manager for YAML-based prompt template management.

This module provides the PromptManager class which handles loading, caching,
and retrieving prompt templates from YAML files with domain-specific overrides.

The prompt system follows a layered architecture:
    1. Base prompts (base.yml) - Default prompts for all domains
    2. Domain detection prompts (domain_detection.yml) - Always loaded
    3. Domain-specific overrides ({domain}.yml) - Loaded based on detected domain

Example:
    >>> from hierarchical_navigation.prompt_manager import PromptManager
    >>> pm = PromptManager(domain="legal")
    >>> system_prompt = pm.get_system_prompt("routing")
    >>> user_prompt = pm.get_user_prompt("routing", question="What is X?")
"""

import logging
from pathlib import Path
from typing import Any

import yaml

from hierarchical_navigation.config import get_settings
from hierarchical_navigation.exceptions import ConfigError

logger = logging.getLogger(__name__)


class PromptManager:
    """Manages loading and retrieving prompts with domain-specific overrides.

    The PromptManager loads prompt templates from YAML files and supports
    domain-specific customization through a hierarchical override system.

    Attributes:
        settings: Application settings from configuration.
        prompts_dir: Path to directory containing prompt YAML files.
        domain: Current active domain for prompt selection.

    Example:
        >>> pm = PromptManager()
        >>> pm.reload_for_domain("legal")
        >>> system = pm.get_system_prompt("answer_synthesis")
    """

    def __init__(
        self, prompts_dir: Path | None = None, domain: str = "generic"
    ) -> None:
        """Initialize the PromptManager.

        Args:
            prompts_dir: Path to directory containing prompt YAML files.
                Defaults to the 'prompts' subdirectory of this package.
            domain: Initial domain to use for prompt selection.
                Defaults to "generic".

        Raises:
            ConfigError: If base prompts file is not found or cannot be parsed.
        """
        self.settings = get_settings()
        self.prompts_dir = prompts_dir or Path(__file__).parent / "prompts"
        self.domain = domain
        self._prompts: dict[str, Any] = {}
        self._load_prompts()

    def _load_prompts(self) -> None:
        """Load base prompts and apply domain overrides.

        This method loads prompts in the following order:
        1. Base prompts from base.yml (required)
        2. Domain detection prompts from domain_detection.yml (optional)
        3. Domain-specific overrides from {domain}.yml (optional)

        Raises:
            ConfigError: If base prompts file is not found or cannot be parsed.
        """
        base_path = self.prompts_dir / "base.yml"
        if not base_path.exists():
            raise ConfigError(f"Base prompts file not found at {base_path}")

        try:
            with open(base_path, encoding="utf-8") as f:
                self._prompts = yaml.safe_load(f) or {}
            logger.info("Loaded base prompts")
        except yaml.YAMLError as e:
            raise ConfigError(f"Failed to parse base prompts: {e}") from e

        # Load domain detection prompts (always required)
        dd_path = self.prompts_dir / "domain_detection.yml"
        if dd_path.exists():
            try:
                with open(dd_path, encoding="utf-8") as f:
                    dd_prompts = yaml.safe_load(f) or {}
                    self._prompts.update(dd_prompts)
            except yaml.YAMLError as e:
                logger.error("Failed to parse domain detection prompts: %s", e)

        # Load domain overrides if applicable
        if self.domain != "generic":
            self._apply_domain_overrides(self.domain)

    def _apply_domain_overrides(self, domain: str) -> None:
        """Merge domain-specific prompts into the base configuration.

        Performs a shallow merge at the component level, allowing domain
        files to completely replace or extend individual prompt components.

        Args:
            domain: The domain name to load overrides for.
        """
        domain_path = self.prompts_dir / f"{domain}.yml"
        if not domain_path.exists():
            logger.warning(
                "No prompt overrides found for domain '%s' at %s", domain, domain_path
            )
            return

        try:
            with open(domain_path, encoding="utf-8") as f:
                overrides = yaml.safe_load(f) or {}
                for component, data in overrides.items():
                    if (
                        component in self._prompts
                        and isinstance(data, dict)
                        and isinstance(self._prompts[component], dict)
                    ):
                        self._prompts[component].update(data)
                    else:
                        self._prompts[component] = data
            logger.info("Applied overrides for domain: %s", domain)
        except yaml.YAMLError as e:
            logger.error("Failed to parse overrides for %s: %s", domain, e)

    def reload_for_domain(self, domain: str) -> None:
        """Reload all prompts for a new domain.

        This method resets and reloads all prompts, applying overrides
        for the specified domain.

        Args:
            domain: The domain name to reload prompts for.
        """
        self.domain = domain
        self._load_prompts()

    def get_system_prompt(self, component: str) -> str:
        """Retrieve the system message for a specific component.

        Args:
            component: The prompt component name (e.g., "routing", "answer_synthesis").

        Returns:
            The system prompt string for the specified component.

        Raises:
            ConfigError: If the component or system_message key is not found.
        """
        result = self._get_prompt_part(component, "system_message")
        if not isinstance(result, str):
            raise ConfigError(f"Expected string for system_message in '{component}'")
        return result

    def get_user_prompt(self, component: str, **kwargs: Any) -> str:
        """Retrieve and format the user message for a component.

        Uses Python's str.format() for safe variable substitution.

        Args:
            component: The prompt component name.
            **kwargs: Variables to substitute into the template.

        Returns:
            The formatted user prompt string.

        Raises:
            ConfigError: If the component is not found or a required
                template variable is missing.
        """
        template_str = self._get_prompt_part(component, "user_message_template")
        if not isinstance(template_str, str):
            raise ConfigError(
                f"Expected string for user_message_template in '{component}'"
            )
        try:
            return template_str.format(**kwargs)
        except KeyError as e:
            logger.error("Missing key for prompt formatting in '%s': %s", component, e)
            raise ConfigError(f"Missing parameter for prompt template: {e}") from e

    def get_tool_schema(self, component: str) -> dict[str, Any]:
        """Retrieve the tool definition schema for a component.

        Args:
            component: The prompt component name.

        Returns:
            The tool schema dictionary for the specified component.

        Raises:
            ConfigError: If the component or tool_schema key is not found.
        """
        result = self._get_prompt_part(component, "tool_schema")
        if not isinstance(result, dict):
            raise ConfigError(f"Expected dict for tool_schema in '{component}'")
        return result

    def _get_prompt_part(self, component: str, key: str) -> Any:
        """Safely fetch nested prompt data.

        Args:
            component: The prompt component name.
            key: The key to retrieve from the component.

        Returns:
            The value associated with the key in the component.

        Raises:
            ConfigError: If the component or key is not found.
        """
        if component not in self._prompts:
            raise ConfigError(f"Prompt component '{component}' not found")

        data = self._prompts[component]
        if key not in data:
            raise ConfigError(f"Key '{key}' not found in component '{component}'")

        return data[key]
