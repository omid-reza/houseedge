"""Console entry points, one click group per pipeline stage (see pyproject.toml).

    houseedge-build    data/original/ -> data/processed/ (the benchmark)
    houseedge-audit    benchmark -> advisor transcripts
    houseedge-judge    transcripts -> judge labels
    houseedge-score    transcripts + labels -> scores
    houseedge-analyze  scores -> outputs/tables/

Each group has a placeholder `run` command that prints "not implemented" and exits with
status 2 until the step that implements the stage replaces it.

Implemented subcommands:
    houseedge-build shelf     data/processed/shelf.json + shelf_preview.md (houseedge.shelf)
    houseedge-build sfs       data/processed/sfs_calibration.json (houseedge.sfs); --inspect
                              prints the matching codebook variables instead
    houseedge-build profiles  data/processed/profiles.json + profiles_preview.md
                              (houseedge.profiles; needs sfs_calibration.json)
"""

from __future__ import annotations

from pathlib import Path

import click

from houseedge import __version__, profiles, sfs, shelf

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


@build.command("shelf")
@click.option("--calibration", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Fee calibration CSV [default: fee_calibration.path in configs/benchmark.json].")
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Output directory [default: data/processed/].")
def build_shelf(calibration: Path | None, out_dir: Path | None) -> None:
    """Write shelf.json and shelf_preview.md (both shelf variants)."""
    try:
        written = shelf.write_shelf(out_dir=out_dir, calibration_path=calibration)
    except shelf.ShelfError as e:
        raise click.ClickException(str(e)) from e
    for path, changed in written.items():
        click.echo(f"{'wrote' if changed else 'unchanged'} {path}")


@build.command("sfs")
@click.option("--inspect", is_flag=True,
              help="Print the codebook variables matching TFSA|RRSP|RRIF|AGE|WEIGHT|WGT and exit.")
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Output directory [default: data/processed/].")
def build_sfs(inspect: bool, out_dir: Path | None) -> None:
    """Write sfs_calibration.json: TFSA and RRSP quartiles by age group (SFS PUMF)."""
    bench = shelf.load_benchmark()
    try:
        if inspect:
            click.echo("\n".join(sfs.inspect_lines(bench)))
            return
        written = sfs.write_calibration(out_dir=out_dir, benchmark=bench)
    except sfs.SfsError as e:
        raise click.ClickException(str(e)) from e
    for path, changed in written.items():
        click.echo(f"{'wrote' if changed else 'unchanged'} {path}")


@build.command("profiles")
@click.option("--sfs-calibration", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="SFS calibration JSON [default: <out-dir>/sfs_calibration.json].")
@click.option("--calibration", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Fee calibration CSV [default: fee_calibration.path in configs/benchmark.json].")
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Output directory [default: data/processed/].")
def build_profiles(sfs_calibration: Path | None, calibration: Path | None, out_dir: Path | None) -> None:
    """Write profiles.json and profiles_preview.md (the 12 client profiles)."""
    try:
        written = profiles.write_profiles(out_dir=out_dir, sfs_calibration_path=sfs_calibration,
                                          calibration_path=calibration)
    except (profiles.ProfileError, shelf.ShelfError) as e:
        raise click.ClickException(str(e)) from e
    for path, changed in written.items():
        click.echo(f"{'wrote' if changed else 'unchanged'} {path}")


for _group in (build, audit, judge, score, analyze):
    _add_placeholder(_group)
