import re
from dataclasses import dataclass
from pathlib import Path
from typing import Union, Optional
import logging

logger = logging.getLogger("log_analysis")


@dataclass
class PerformanceStats:
    """Container for performance statistics."""

    n_requests: int = 0
    prompt_tokens_total: int = 0
    prompt_time_total: float = 0.0  # ms
    eval_tokens_total: int = 0
    eval_time_total: float = 0.0  # ms

    @property
    def prompt_throughput(self) -> float:
        """Prompt processing throughput in tokens/s."""
        if self.prompt_time_total > 0:
            return self.prompt_tokens_total / (self.prompt_time_total / 1000)
        return 0.0

    @property
    def eval_throughput(self) -> float:
        """Generation throughput in tokens/s."""
        if self.eval_time_total > 0:
            return self.eval_tokens_total / (self.eval_time_total / 1000)
        return 0.0

    @property
    def avg_prompt_tokens_per_request(self) -> float:
        """Average prompt length per request."""
        return (
            self.prompt_tokens_total / self.n_requests if self.n_requests > 0 else 0.0
        )

    @property
    def avg_eval_tokens_per_request(self) -> float:
        """Average generated length per request."""
        return self.eval_tokens_total / self.n_requests if self.n_requests > 0 else 0.0

    @property
    def avg_prompt_time_per_request(self) -> float:
        """Average prompt processing time per request in seconds."""
        return (
            (self.prompt_time_total / self.n_requests / 1000)
            if self.n_requests > 0
            else 0.0
        )

    @property
    def avg_eval_time_per_request(self) -> float:
        """Average generation time per request in seconds."""
        return (
            (self.eval_time_total / self.n_requests / 1000)
            if self.n_requests > 0
            else 0.0
        )


def log_analysis(log_path: Union[str, Path]) -> Optional[PerformanceStats]:
    """Analyze a llama-server log file.

    Args:
        log_path: Path to the log file.

    Returns:
        A PerformanceStats object, or None on failure.
    """
    log_file = Path(log_path)
    if not log_file.exists():
        print(f"Error: log file does not exist - {log_path}")
        return None

    # Compile regex patterns
    pat_prompt = re.compile(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
    )
    pat_eval = re.compile(r"^\s*eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")

    stats = PerformanceStats()
    have_prompt_for_current = False  # Whether the current request already has a prompt line

    try:
        with open(log_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                # Match prompt eval lines
                m1 = pat_prompt.search(line)
                if m1:
                    try:
                        time_ms = float(m1.group(1))
                        tokens = int(m1.group(2))
                        stats.prompt_time_total += time_ms
                        stats.prompt_tokens_total += tokens
                        have_prompt_for_current = True
                    except ValueError as e:
                        print(f"Warning: failed to parse line {line_num} - {e}")
                    continue

                # Match eval lines
                m2 = pat_eval.search(line)
                if m2:
                    try:
                        time_ms = float(m2.group(1))
                        tokens = int(m2.group(2))
                        stats.eval_time_total += time_ms
                        stats.eval_tokens_total += tokens

                        # Count a request only if prompt appears before eval in the same sequence
                        if have_prompt_for_current:
                            stats.n_requests += 1
                            have_prompt_for_current = False
                    except ValueError as e:
                        logger.warning(f"Warning: failed to parse line {line_num} - {e}")
                    continue

    except Exception as e:
        logger.error(f"Error: failed to read log file - {e}")
        return None

    # Print summary
    _print_stats(stats)

    return stats


def _print_stats(stats: PerformanceStats) -> None:
    """Print performance statistics.

    Args:
        stats: Performance statistics object.
    """
    logging.info("===================== Performance Summary =====================")
    if stats.n_requests == 0:
        logging.warning("No complete request data was extracted")
        return

    logging.info(f"Total requests:       {stats.n_requests}")
    logging.info(f"Total prompt tokens:  {stats.prompt_tokens_total}")
    logging.info(f"Total eval tokens:    {stats.eval_tokens_total}")

    logging.info("--- Throughput ---")
    logging.info(f"Prompt throughput:    {stats.prompt_throughput:.2f} tokens/s")
    logging.info(f"Eval throughput:      {stats.eval_throughput:.2f} tokens/s")

    logging.info("--- Timing ---")
    logging.info(f"Total prompt time:    {stats.prompt_time_total / 1000:.2f} s")
    logging.info(f"Total eval time:      {stats.eval_time_total / 1000:.2f} s")

    logging.info("--- Per-request Averages ---")
    logging.info(f"Average prompt length: {stats.avg_prompt_tokens_per_request:.2f} tokens/req")
    logging.info(f"Average eval length:   {stats.avg_eval_tokens_per_request:.2f} tokens/req")
    logging.info(f"Average prompt time:   {stats.avg_prompt_time_per_request:.3f} s/req")
    logging.info(f"Average eval time:     {stats.avg_eval_time_per_request:.3f} s/req")
    logging.info("================================================")


# Analyze a single log file
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        log_file = sys.argv[1]
    else:
        log_file = "llama-server.log"

    print(f"Analyzing log file: {log_file}")
    stats = log_analysis(log_file)

    if stats is None:
        print("Log analysis failed")
        sys.exit(1)
    elif stats.n_requests == 0:
        print("No valid performance data found")
        sys.exit(1)
    else:
        print("Log analysis completed")
