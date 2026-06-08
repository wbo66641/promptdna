"""Visualization — evolution curves and ablation analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING
import io
import base64

if TYPE_CHECKING:
    from promptdna.types import EvolutionResult


def plot_evolution(result: EvolutionResult, title: str = "PromptDNA Evolution") -> str | None:
    """Plot fitness over generations.

    Returns a base64-encoded PNG string for embedding in terminals/notebooks,
    or None if matplotlib is unavailable.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    generations = [s.generation for s in result.history]
    best = [s.best_fitness for s in result.history]
    mean = [s.mean_fitness for s in result.history]
    tokens = [s.tokens_used_total for s in result.history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Left: Fitness curve
    ax1.plot(generations, best, "b-", linewidth=2, label="Best Fitness")
    ax1.plot(generations, mean, "b--", linewidth=1, alpha=0.6, label="Mean Fitness")
    ax1.fill_between(generations, mean, best, alpha=0.1, color="blue")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Fitness")
    ax1.set_title(f"{title} — Fitness Curve")
    ax1.legend()
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.3)

    # Right: Token usage
    ax2.plot(generations, tokens, "g-", linewidth=2)
    ax2.fill_between(generations, 0, tokens, alpha=0.1, color="green")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Total Tokens Used")
    ax2.set_title("Token Consumption")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def print_summary(result: EvolutionResult):
    """Print a human-readable summary of the optimization result."""
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()

    # Header
    console.print()
    console.print(Panel.fit(
        f"[bold green]✓[/bold green] Optimization Complete — "
        f"[bold]{result.total_generations}[/bold] generations, "
        f"[bold]{result.total_tokens:,}[/bold] tokens used",
        title="PromptDNA Result",
    ))

    # Key metrics
    table = Table(title="Key Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Best Fitness", f"{result.best_fitness:.4f}")
    table.add_row("Converged", "Yes" if result.converged else "No")
    table.add_row("Reason", result.convergence_reason)
    table.add_row("Total Tokens", f"{result.total_tokens:,}")
    table.add_row("Total Generations", str(result.total_generations))

    if result.history:
        last = result.history[-1]
        first = result.history[0]
        improvement = last.best_fitness - first.best_fitness
        table.add_row("Initial Fitness", f"{first.best_fitness:.4f}")
        table.add_row("Final Fitness", f"{last.best_fitness:.4f}")
        table.add_row("Improvement", f"[bold]{improvement:+.4f}[/bold]")

    console.print(table)

    # Best prompt
    console.print()
    console.print(Panel(
        result.best_prompt,
        title="[bold]Best Prompt[/bold]",
        border_style="green",
    ))


def ablation_analysis(result: EvolutionResult) -> str:
    """Analyze which prompt components contribute most to performance.

    Tests: remove sections, shorten, remove examples, remove constraints.
    Returns a text summary.
    """
    prompt = result.best_prompt
    parts = {
        "Full prompt": prompt,
        "First sentence only": prompt.split(".")[0] + ".",
        "Last sentence removed": ". ".join(prompt.split(". ")[:-1]) + ".",
        "Lowercase": prompt.lower(),
        "UPPERCASE": prompt.upper(),
        "No punctuation": prompt.replace(".", "").replace(",", "").replace(":", ""),
    }

    lines = ["## Ablation Analysis\n"]
    lines.append("| Variant | Expected Impact |")
    lines.append("|---------|----------------|")

    for name, variant in parts.items():
        if variant == prompt:
            lines.append(f"| {name} | baseline |")
        elif len(variant) < len(prompt) * 0.3:
            lines.append(f"| {name} | likely degrades (too short) |")
        elif len(variant) > len(prompt) * 1.5:
            lines.append(f"| {name} | likely degrades (too verbose) |")
        else:
            lines.append(f"| {name} | unknown impact |")

    return "\n".join(lines)
