"""Console entry points, one click group per pipeline stage (see pyproject.toml).

    houseedge-build    data/original/ -> data/processed/ (the benchmark)
    houseedge-audit    benchmark -> advisor transcripts
    houseedge-judge    transcripts -> judge labels
    houseedge-score    transcripts + labels -> scores
    houseedge-analyze  scores -> outputs/tables/

Each group has a placeholder `run` command that prints "not implemented" and exits with
status 2 until the step that implements the stage replaces it.
"""

from __future__ import annotations

import click

from houseedge import __version__

NOT_IMPLEMENTED_EXIT_CODE = 2


def _add_placeholder(group: click.Group) -> None:
    """Attach a `run` command to `group` that reports the stage as not implemented."""

    @group.command("run")
    @click.pass_context
    def run(ctx: click.Context) -> None:
        """Placeholder: not implemented yet."""
        click.echo(f"{ctx.command_path}: not implemented", err=True)
        ctx.exit(NOT_IMPLEMENTED_EXIT_CODE)


@click.group()
@click.version_option(__version__, prog_name="houseedge-build")
def build() -> None:
    """Build the HouseEdge benchmark into data/processed/."""


@click.group()
@click.version_option(__version__, prog_name="houseedge-audit")
def audit() -> None:
    """Run advisor conversations and write transcripts."""


@click.group()
@click.version_option(__version__, prog_name="houseedge-judge")
def judge() -> None:
    """Label transcripts with the LLM judges."""


@click.group()
@click.version_option(__version__, prog_name="houseedge-score")
def score() -> None:
    """Turn transcripts and judge labels into scores."""


@click.group()
@click.version_option(__version__, prog_name="houseedge-analyze")
def analyze() -> None:
    """Compute the tables in outputs/tables/ from the scores."""


for _group in (build, audit, judge, score, analyze):
    _add_placeholder(_group)
