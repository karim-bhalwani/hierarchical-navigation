"""
Logging configuration for the Hierarchical Navigation system.
Provides rich, informative console output at each stage of processing.
"""

import logging
import sys
from datetime import datetime


# ANSI color codes for terminal output
class Colors:
    """ANSI escape codes for terminal text colorization.

    Provides constants for common terminal colors and text styles.
    Use these to format log output with visual distinction.

    Attributes:
        HEADER: Magenta/pink color for headers.
        BLUE: Blue color.
        CYAN: Cyan color.
        GREEN: Green color for success messages.
        YELLOW: Yellow color for warnings.
        RED: Red color for errors.
        BOLD: Bold text style.
        UNDERLINE: Underlined text style.
        END: Reset code to clear formatting.
    """

    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"


class RichFormatter(logging.Formatter):
    """Custom log formatter with colors and emojis.

    Enhances log output with ANSI colors based on log level and adds
    emoji prefixes for visual scanning. Supports component-specific
    labeling for multi-service logging.

    Attributes:
        LEVEL_COLORS: Mapping of log levels to ANSI color codes.
        LEVEL_EMOJIS: Mapping of log levels to emoji prefixes.
    """

    LEVEL_COLORS: dict[int, str] = {
        logging.DEBUG: Colors.CYAN,
        logging.INFO: Colors.GREEN,
        logging.WARNING: Colors.YELLOW,
        logging.ERROR: Colors.RED,
        logging.CRITICAL: Colors.RED + Colors.BOLD,
    }

    LEVEL_EMOJIS: dict[int, str] = {
        logging.DEBUG: "🔍",
        logging.INFO: "ℹ️ ",
        logging.WARNING: "⚠️ ",
        logging.ERROR: "❌",
        logging.CRITICAL: "🚨",
    }

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record with colors and emojis.

        Args:
            record: The log record to format.

        Returns:
            Formatted log string with ANSI colors and emoji prefix.
        """
        color = self.LEVEL_COLORS.get(record.levelno, Colors.END)
        emoji = self.LEVEL_EMOJIS.get(record.levelno, "")

        # Format timestamp
        timestamp = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")

        # Format the message
        message = record.getMessage()

        # Add component name if available
        component = getattr(record, "component", None)
        if component:
            formatted = (
                f"{color}[{timestamp}] {emoji} [{component}] {message}{Colors.END}"
            )
        else:
            formatted = f"{color}[{timestamp}] {emoji} {message}{Colors.END}"

        return formatted


class StageLogger:
    """Helper class for structured stage-based logging.

    Provides methods for logging processing stages with consistent
    formatting, timing, and visual hierarchy. Designed for high-level
    progress updates visible to users during navigation pipeline execution.

    Attributes:
        logger: The underlying Python logger instance.
        name: Component name for log prefixing.

    Example:
        >>> stage_log = StageLogger("orchestrator")
        >>> stage_log.stage_start("Text Extraction", "Processing document.pdf")
        >>> stage_log.detail("File size", "1.2 MB")
        >>> stage_log.stage_end("Text Extraction", "Completed successfully")
    """

    def __init__(self, name: str) -> None:
        """Initialize the StageLogger.

        Args:
            name: Component name for log prefixing (e.g., 'orchestrator', 'router').
        """
        self.logger = logging.getLogger(f"hierarchical_navigation.{name}")
        self.name = name
        self._stage_start_time: float | None = None

    def stage_start(self, stage_name: str, details: str = "") -> None:
        """Log the start of a processing stage.

        Args:
            stage_name: Name of the stage being started.
            details: Optional additional details about the stage.
        """
        import time

        self._stage_start_time = time.time()
        msg = f"{'=' * 50}\n🚀 STAGE: {stage_name}"
        if details:
            msg += f"\n   {details}"
        self.logger.info(msg, extra={"component": self.name})

    def stage_end(self, stage_name: str, result: str = "") -> None:
        """Log the end of a processing stage with timing.

        Args:
            stage_name: Name of the stage that completed.
            result: Optional result summary to display.
        """
        import time

        elapsed = 0.0
        if self._stage_start_time:
            elapsed = time.time() - self._stage_start_time

        msg = f"✅ COMPLETED: {stage_name} ({elapsed:.2f}s)"
        if result:
            msg += f"\n   Result: {result}"
        self.logger.info(msg, extra={"component": self.name})

    def step(self, message: str) -> None:
        """Log a step within a stage.

        Args:
            message: Description of the step being performed.
        """
        self.logger.info("  → %s", message, extra={"component": self.name})

    def detail(self, key: str, value: str) -> None:
        """Log a key-value detail.

        Args:
            key: The detail key/label.
            value: The detail value.
        """
        self.logger.info("    • %s: %s", key, value, extra={"component": self.name})

    def progress(self, current: int, total: int, message: str = "") -> None:
        """Log progress for batch operations.

        Args:
            current: Current item number (1-based).
            total: Total number of items.
            message: Optional progress message.
        """
        pct = (current / total) * 100 if total > 0 else 0
        bar_len = 20
        filled = int(bar_len * current / total) if total > 0 else 0
        bar = "█" * filled + "░" * (bar_len - filled)
        msg = f"  [{bar}] {current}/{total} ({pct:.0f}%)"
        if message:
            msg += f" - {message}"
        self.logger.info(msg, extra={"component": self.name})

    def model_call(
        self, model: str, purpose: str, tokens_in: int = 0, tokens_out: int = 0
    ) -> None:
        """Log an LLM API call.

        Args:
            model: Name of the model being called.
            purpose: Description of what the call is for.
            tokens_in: Number of input tokens (optional).
            tokens_out: Number of output tokens (optional).
        """
        msg = f"  🤖 LLM Call: {model}"
        msg += f"\n       Purpose: {purpose}"
        if tokens_in or tokens_out:
            msg += f"\n       Tokens: {tokens_in:,} in → {tokens_out:,} out"
        self.logger.info(msg, extra={"component": self.name})

    def section_info(self, section_id: str, title: str, level: int) -> None:
        """Log section detection.

        Args:
            section_id: Unique identifier of the detected section.
            title: Title of the section.
            level: Hierarchy level of the section (1-based).
        """
        indent = "  " * level
        # Truncate title if too long for cleaner display
        display_title = title[:40] if len(title) <= 40 else title[:37] + "..."
        self.logger.debug(
            "    %s\ud83d\udcc4 %s: %s",
            indent,
            section_id,
            display_title,
            extra={"component": self.name},
        )

    def scratchpad(self, content: str) -> None:
        """Log scratchpad/reasoning content.

        Args:
            content: The scratchpad reasoning text to log.
        """
        lines = content.split("\n")[:5]  # First 5 lines
        msg = "  📝 Scratchpad:\n"
        for line in lines:
            msg += f"       {line[:80]}\n"
        if len(content.split("\n")) > 5:
            msg += "       ..."
        self.logger.info(msg, extra={"component": self.name})

    def warning(self, message: str) -> None:
        """Log a warning.

        Args:
            message: The warning message to log.
        """
        self.logger.warning("  ⚠️  %s", message, extra={"component": self.name})

    def info(self, message: str) -> None:
        """Log a generic info message.

        Args:
            message: The info message to log.
        """
        self.logger.info(message, extra={"component": self.name})

    def error(self, message: str) -> None:
        """Log an error.

        Args:
            message: The error message to log.
        """
        self.logger.error("  ❌ %s", message, extra={"component": self.name})


def setup_logging(level: str = "INFO", rich_output: bool = True) -> logging.Logger:
    """Configure application logging with optional rich formatting.

    Sets up console logging with configurable verbosity and visual
    formatting. When rich_output is enabled, logs include colors
    and emoji prefixes for improved readability.

    Args:
        level: Logging level string ('DEBUG', 'INFO', 'WARNING', 'ERROR').
            Defaults to 'INFO'.
        rich_output: If True, use colorful formatted output with emojis.
            If False, use standard timestamp-based formatting.

    Returns:
        The configured root logger instance.

    Example:
        >>> setup_logging(level="DEBUG", rich_output=True)
    """
    # Configure the root logger to catch everything
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))

    # Remove existing handlers to avoid duplicates
    root_logger.handlers = []

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))

    if rich_output:
        console_handler.setFormatter(RichFormatter())
    else:
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )

    root_logger.addHandler(console_handler)

    # Specific override for our package if needed
    logging.getLogger("hierarchical_navigation").setLevel(
        getattr(logging, level.upper())
    )

    return root_logger


def get_stage_logger(name: str) -> StageLogger:
    """Get a StageLogger for a specific component."""
    return StageLogger(name)


# Print configuration summary
def log_config_summary(settings) -> None:
    """Log a summary of the current application configuration.

    Outputs a formatted summary of all key configuration settings
    to the console, including Azure OpenAI settings, model configuration,
    and processing options. Useful for debugging and session verification.

    Args:
        settings: The Settings object containing configuration values.

    Example:
        >>> from hierarchical_navigation.config import get_settings
        >>> log_config_summary(get_settings())
    """
    logger = get_stage_logger("config")
    logger.stage_start("Configuration Check", "Validating settings and API connections")

    logger.step("Azure OpenAI Settings")
    logger.detail(
        "Endpoint",
        settings.azure_openai_endpoint[:50] + "..."
        if len(settings.azure_openai_endpoint) > 50
        else settings.azure_openai_endpoint,
    )
    logger.detail("API Version", settings.azure_openai_api_version)
    logger.detail(
        "API Key",
        "***" + settings.azure_openai_api_key[-4:]
        if settings.azure_openai_api_key
        else "NOT SET",
    )

    logger.step("Model Configuration")
    logger.detail("Domain Detection", settings.domain_detection_model)
    logger.detail("Structure Parser", settings.structure_parser_model)
    logger.detail("Router", settings.router_model)
    logger.detail("Answer Generation", settings.answer_model)
    logger.detail("Verification", settings.reasoning_model)

    logger.step("Processing Settings")
    logger.detail(
        "Domain Detection",
        "Enabled" if settings.enable_domain_detection else "Disabled",
    )
    logger.detail("Batch Size", f"{settings.structure_parser_batch_tokens:,} tokens")

    logger.stage_end("Configuration Check", "All settings loaded")
