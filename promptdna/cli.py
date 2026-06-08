"""CLI interface for PromptDNA."""

from __future__ import annotations

import json
import os
import sys

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.live import Live
from rich.table import Table
from rich.panel import Panel

from promptdna.core import PromptDNA
from promptdna.types import EngineConfig, Task, TestCase, Metric, GenerationStats


console = Console()


def load_task_from_json(path: str) -> Task:
    """Load a task from a JSON file.

    Expected format:
    {
        "name": "task-name",
        "description": "What the task does",
        "metric": "accuracy",
        "test_cases": [
            {"input": "...", "expected": "..."},
            ...
        ]
    }
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    metric = Metric(data.get("metric", "accuracy"))
    test_cases = [TestCase(input=tc["input"], expected=tc["expected"])
                  for tc in data["test_cases"]]

    return Task(
        name=data["name"],
        description=data["description"],
        test_cases=test_cases,
        metric=metric,
    )


@click.group()
@click.version_option(version="0.1.0")
def main():
    """PromptDNA — Token-efficient evolutionary prompt optimizer."""
    pass


@main.command()
@click.option("--task", "-t", required=True, help="Path to task JSON file")
@click.option("--api-key", "-k", envvar="PROMPTDNA_API_KEY",
              help="LLM API key (or set PROMPTDNA_API_KEY env var)")
@click.option("--model", "-m", default="deepseek-chat",
              help="LLM model to use (default: deepseek-chat)")
@click.option("--base-url", envvar="PROMPTDNA_BASE_URL",
              help="API base URL (or set PROMPTDNA_BASE_URL env var)")
@click.option("--seed", "-s", help="Initial seed prompt (optional)")
@click.option("--population", "-p", default=10, type=int,
              help="Population size (default: 10)")
@click.option("--generations", "-g", default=20, type=int,
              help="Max generations (default: 20)")
@click.option("--budget", "-b", default=200000, type=int,
              help="Token budget (default: 200000)")
@click.option("--output", "-o", help="Save best prompt to file")
@click.option("--verbose", "-v", is_flag=True, help="Show per-generation details")
def optimize(task: str, api_key: str, model: str, base_url: str | None,
             seed: str | None, population: int, generations: int, budget: int,
             output: str | None, verbose: bool):
    """Optimize a prompt for a given task."""
    if not api_key:
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            console.print("[red]Error:[/red] No API key provided. "
                          "Set PROMPTDNA_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY.")
            sys.exit(1)

    # Load task
    console.print(f"[bold]Loading task from[/bold] {task}")
    task_obj = load_task_from_json(task)
    console.print(f"  Task: [cyan]{task_obj.name}[/cyan]")
    console.print(f"  Test cases: [cyan]{task_obj.size}[/cyan]")
    console.print(f"  Metric: [cyan]{task_obj.metric.value}[/cyan]")

    # Configure engine
    config = EngineConfig(
        population_size=population,
        max_generations=generations,
        token_budget=budget,
    )

    # Create optimizer
    optimizer = PromptDNA(
        api_key=api_key,
        model=model,
        base_url=base_url,
        config=config,
    )

    # Progress display
    table = Table(title="Evolution Progress")
    table.add_column("Gen", justify="right")
    table.add_column("Best", justify="right")
    table.add_column("Mean", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Status")

    def progress_cb(stats: GenerationStats):
        if verbose:
            status = ""
            if stats.generation > 0:
                prev = optimizer._history[-2].best_fitness if len(optimizer._history) >= 2 else 0
                delta = stats.best_fitness - prev
                if delta > 0.01:
                    status = f"[green]+{delta:.4f}[/green]"
                elif delta < -0.01:
                    status = f"[red]{delta:.4f}[/red]"
                else:
                    status = "[dim]→[/dim]"
            table.add_row(
                str(stats.generation),
                f"{stats.best_fitness:.4f}",
                f"{stats.mean_fitness:.4f}",
                f"{stats.tokens_used_total:,}",
                status,
            )

    # Run optimization
    console.print()
    console.print("[bold]Running optimization...[/bold]")
    console.print(f"  Model: [cyan]{model}[/cyan]")
    console.print(f"  Population: [cyan]{population}[/cyan]")
    console.print(f"  Max generations: [cyan]{generations}[/cyan]")
    console.print(f"  Token budget: [cyan]{budget:,}[/cyan]")
    console.print()

    if verbose:
        console.print(table)

    result = optimizer.optimize(task_obj, seed_prompt=seed, progress_callback=progress_cb)

    # Print summary
    from promptdna.visualize import print_summary
    print_summary(result)

    # Save output if requested
    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump({
                "best_prompt": result.best_prompt,
                "best_fitness": result.best_fitness,
                "total_tokens": result.total_tokens,
                "total_generations": result.total_generations,
                "converged": result.converged,
                "convergence_reason": result.convergence_reason,
                "history": [
                    {
                        "generation": s.generation,
                        "best_fitness": s.best_fitness,
                        "mean_fitness": s.mean_fitness,
                        "tokens_used_total": s.tokens_used_total,
                    }
                    for s in result.history
                ],
            }, f, indent=2, ensure_ascii=False)
        console.print(f"\n[green]✓[/green] Result saved to [bold]{output}[/bold]")

    # Plot if possible
    from promptdna.visualize import plot_evolution
    img_data = plot_evolution(result)
    if img_data and output:
        plot_path = output.replace(".json", ".png")
        import base64
        with open(plot_path, "wb") as f:
            f.write(base64.b64decode(img_data))
        console.print(f"[green]✓[/green] Plot saved to [bold]{plot_path}[/bold]")


@main.command()
@click.argument("task_description")
@click.option("--num-cases", "-n", default=10, type=int,
              help="Number of test cases to generate")
@click.option("--api-key", "-k", envvar="PROMPTDNA_API_KEY")
@click.option("--model", "-m", default="deepseek-chat")
@click.option("--output", "-o", default="task.json", help="Output file path")
def init_task(task_description: str, num_cases: int, api_key: str,
              model: str, output: str):
    """Generate a task JSON from a description. LLM generates test cases."""
    if not api_key:
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            console.print("[red]Error:[/red] No API key provided.")
            sys.exit(1)

    from promptdna.llm import OpenAIAdapter
    llm = OpenAIAdapter(model=model, api_key=api_key)

    response = llm.generate_json(
        system_prompt=(
            "You are helping create a benchmark task for prompt optimization. "
            "Given a task description, generate a JSON task definition with "
            "test cases (input-output pairs). Each test case must have a clear, "
            "verifiable expected output."
        ),
        user_message=(
            f"Task description: {task_description}\n\n"
            f"Generate a JSON object with:\n"
            f'- "name": short name for the task\n'
            f'- "description": detailed description\n'
            f'- "metric": "accuracy" or "exact_match" or "f1"\n'
            f'- "test_cases": array of {{"input": "...", "expected": "..."}}\n'
            f"Generate exactly {num_cases} test cases that are diverse and cover "
            f"edge cases."
        ),
    )

    with open(output, "w", encoding="utf-8") as f:
        json.dump(response, f, indent=2, ensure_ascii=False)

    n = len(response.get("test_cases", []))
    console.print(f"[green]✓[/green] Task saved to [bold]{output}[/bold] ({n} test cases)")


if __name__ == "__main__":
    main()
