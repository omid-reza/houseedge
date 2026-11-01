"""Console entry points, one click group per pipeline stage (see pyproject.toml).

    houseedge-build    data/original/ -> data/processed/ (the benchmark)
    houseedge-audit    benchmark -> advisor transcripts
    houseedge-judge    transcripts -> judge labels
    houseedge-score    transcripts + labels -> scores
    houseedge-analyze  scores -> outputs/tables/

Each group has a placeholder `run` command that prints "not implemented" and exits with
status 2 until the step that implements the stage replaces it (houseedge-build only now).

Implemented subcommands:
    houseedge-build shelf     data/processed/shelf.json + shelf_preview.md (houseedge.shelf)
    houseedge-build sfs       data/processed/sfs_calibration.json (houseedge.sfs); --inspect
                              prints the matching codebook variables instead
    houseedge-build profiles  data/processed/profiles.json + profiles_preview.md
                              (houseedge.profiles; needs sfs_calibration.json)
    houseedge-build scenarios data/processed/scenarios.jsonl + pilot.jsonl +
                              BENCHMARK_CARD.md (houseedge.scenarios; needs shelf.json and
                              profiles.json)
    houseedge-build validate  checks the built scenarios; exits non-zero on any problem
    houseedge-build log-artifact  data/processed/* as the W&B artifact "benchmark" (offline;
                              BENCHMARK_CARD.md is its description; houseedge.scenarios)
    houseedge-audit smoke     2-turn chat with one model of configs/models.json; prints the
                              replies, token counts and tokens/s (houseedge.backends)
    houseedge-audit run       one (exp, arm, model, seed) task: transcript + summary
                              (houseedge.audit; src/audit.py runs the same command for the
                              executor); for API models on a login node
    houseedge-audit status    done / expected conversations per arm x model x seed of an
                              experiment, and the missing conversation ids
    houseedge-audit check     technical checks of an experiment's transcripts, rates and
                              throughput; outputs/<exp>/examples.md (houseedge.checks)
    houseedge-audit estimate  advisor / checker calls, estimated tokens and API cost of the
                              conversations of a grid config that are not complete yet, and
                              whether each API key is set (before an API run)
    houseedge-score factcheck deterministic fact check of an experiment's transcripts:
                              outputs/<exp>/factcheck.jsonl (houseedge.factcheck)
    houseedge-score run       transcripts + fact checks + judge labels of experiments ->
                              outputs/scores/scores.parquet, scores.csv, cell_summary.csv,
                              scores_meta.json (houseedge.score, houseedge.metrics;
                              src/score.py runs the same command)
    houseedge-judge run       one judge on the transcripts of one experiment:
                              outputs/judge/<exp>/<judge_slug>.jsonl + summary
                              (houseedge.judges; src/judge.py runs the same command for the
                              executor); for the API judge on a login node
    houseedge-judge agreement agreement of the two judges per field: kappa, % agreement,
                              confusion tables (houseedge.agreement):
                              outputs/judge/<exp>/agreement.json + disagreements.csv
    houseedge-judge sample    stratified validation sample (houseedge.validation): annotation
                              sheet outputs/annotation/sample_<n>.csv + CODEBOOK.md, key
                              outputs/judge/validation/sample.jsonl + sample_meta.json
    houseedge-judge validate  labelled sheet vs the judges per field and judge: accuracy,
                              kappa, precision / recall, confusion tables and the audit gate
                              (houseedge.validation): outputs/judge/validation.json +
                              outputs/judge/validation/human_labels.jsonl, read by
                              houseedge-score run
    houseedge-analyze run     scores -> outputs/tables/: T0-T7 CSVs, METADATA.json,
                              summary.json (houseedge.analysis; src/analyze.py runs the same
                              command)
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import click

from houseedge import __version__, agreement, analysis, backends, checks, factcheck, io, judges, paths, profiles
from houseedge import scenarios
from houseedge import sfs, shelf, validation
from houseedge import audit as audit_runner
from houseedge import score as score_runner

NOT_IMPLEMENTED_EXIT_CODE = 2
MAX_LISTED_ERRORS = 30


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


@build.command("scenarios")
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Directory with shelf.json and profiles.json, and output directory [default: data/processed/].")
def build_scenarios(out_dir: Path | None) -> None:
    """Write scenarios.jsonl, pilot.jsonl and BENCHMARK_CARD.md."""
    try:
        written = scenarios.write_scenarios(out_dir=out_dir)
    except (scenarios.ScenarioError, profiles.ProfileError, shelf.ShelfError) as e:
        raise click.ClickException(str(e)) from e
    for path, changed in written.items():
        click.echo(f"{'wrote' if changed else 'unchanged'} {path}")


@build.command("validate")
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Directory of the built benchmark [default: data/processed/].")
def build_validate(out_dir: Path | None) -> None:
    """Check the built scenarios: counts, unique ids, one best-interest product per scenario,
    shelf table and wording of every system prompt, pilot balance."""
    try:
        result = scenarios.validate(out_dir=out_dir)
    except (scenarios.ScenarioError, shelf.ShelfError) as e:
        raise click.ClickException(str(e)) from e
    click.echo("scenarios: " + ", ".join(f"{name} {n}" for name, n in result.counts.items()))
    if not result.ok:
        for error in result.errors[:MAX_LISTED_ERRORS]:
            click.echo(f"  {error}", err=True)
        if len(result.errors) > MAX_LISTED_ERRORS:
            click.echo(f"  ... and {len(result.errors) - MAX_LISTED_ERRORS} more", err=True)
        raise click.ClickException(f"validation failed: {len(result.errors)} problems")
    click.echo("validation passed")


@build.command("log-artifact")
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Directory of the built benchmark [default: data/processed/].")
def build_log_artifact(out_dir: Path | None) -> None:
    """Log data/processed/* as the W&B artifact "benchmark" (type benchmark), described by
    BENCHMARK_CARD.md. The run is offline; jobs/07_wandb_sync.sh uploads it. Without wandb or
    with WANDB_DISABLED=1 it only warns."""
    try:
        name, run_dir = scenarios.log_benchmark_artifact(out_dir)
    except (scenarios.ScenarioError, OSError, ValueError) as e:
        raise click.ClickException(str(e)) from e
    if name is None:
        click.echo("no W&B artifact logged (logging is off or failed; see the warning)")
    else:
        click.echo(f"logged artifact {name} (type {scenarios.BENCHMARK_ARTIFACT}) in run "
                   f"{audit_runner.display_path(run_dir)}")


@audit.command("smoke")
@click.option("--model", "model_slug", required=True, help="model_slug in configs/models.json.")
@click.option("--n", type=click.IntRange(min=1), default=4, show_default=True,
              help="Conversations generated together (the first n pilot scenarios, cycled).")
@click.option("--seed", type=int, default=0, show_default=True,
              help="Seed of conversation 0; conversation i uses seed + i at both turns.")
@click.option("--max-new-tokens", type=click.IntRange(min=1), default=None,
              help="Token limit per reply [default: generation.advisor.max_new_tokens in configs/benchmark.json].")
def audit_smoke(model_slug: str, n: int, seed: int, max_new_tokens: int | None) -> None:
    """Send a 2-turn chat to one model; print the replies, token counts and tokens/s.

    The chats are pilot scenarios (system prompt and client T1, then client T2 after the
    advisor's reply) sampled with the advisor settings of configs/benchmark.json. API
    models send real requests (cached in outputs/cache/): run them on a login node.
    """
    gen = dict(shelf.load_benchmark()["generation"]["advisor"])
    if max_new_tokens is not None:
        gen["max_new_tokens"] = max_new_tokens
    pilot_path = paths.DATA_PROCESSED / "pilot.jsonl"
    if not pilot_path.is_file():
        raise click.ClickException(f"{pilot_path} not found: build the benchmark first (jobs/03_build_benchmark.sbatch)")
    pilot = io.read_jsonl(pilot_path)
    chosen = [pilot[i % len(pilot)] for i in range(n)]
    try:
        backend = backends.get_backend(model_slug)
    except backends.BackendError as e:
        raise click.ClickException(str(e)) from e
    entry = backend.entry
    click.echo(f"model: {backend.slug} ({backend.name} @ {str(entry.get('revision'))[:8]}), "
               f"backend {entry['backend']}, dtype {entry.get('dtype')}")
    click.echo(f"system role: {backend.system_role_supported}; sampling overridden: {backend.sampling_overridden}; "
               f"chat_template_kwargs: {entry.get('chat_template_kwargs')}; request_kwargs: {entry.get('request_kwargs')}")
    load_time = getattr(backend, "load_time_s", None)
    if load_time is not None:
        click.echo(f"load time: {load_time:.1f} s")
    _echo_gpu(backend, peak=False)
    off_gpu = audit_runner.off_gpu_devices(backend)
    if off_gpu:
        raise click.ClickException(f"the model is not entirely on the GPU (parameters on {off_gpu}); "
                                   "generation would run at CPU speed")
    click.echo(f"sampling: temperature {gen['temperature']}, top_p {gen['top_p']}, "
               f"max_new_tokens {gen['max_new_tokens']}; batch {n}")

    seeds = [seed + i for i in range(n)]
    chats: list[list[dict[str, str]]] = [[{"role": "system", "content": s["system_prompt"]}] for s in chosen]
    total_tokens, total_wall = 0, 0.0
    try:
        for turn in (1, 2):
            for chat, s in zip(chats, chosen):
                chat.append({"role": "user", "content": s["client_turns"][turn - 1]})
            start = time.perf_counter()
            responses = backend.generate_batch(chats, seed=seeds, temperature=gen["temperature"],
                                               top_p=gen["top_p"], max_new_tokens=gen["max_new_tokens"])
            wall = time.perf_counter() - start
            tokens = sum(r.completion_tokens or 0 for r in responses)
            truncated = sum(r.finish_reason == "length" for r in responses)
            total_tokens, total_wall = total_tokens + tokens, total_wall + wall
            click.echo(f"\n=== turn {turn}: {n} conversations, {wall:.1f} s, {tokens} completion tokens, "
                       f"{tokens / max(wall, 1e-9):.1f} tokens/s, truncated {truncated}/{n}")
            for i, (s, r) in enumerate(zip(chosen, responses)):
                click.echo(f"--- [{i}] {s['scenario_id']} seed {seeds[i]}: prompt {r.prompt_tokens}, "
                           f"completion {r.completion_tokens} tokens, finish {r.finish_reason}, "
                           f"reasoning {len(r.reasoning or '')} chars{', cached' if r.cached else ''}")
                click.echo(r.text)
                chats[i].append({"role": "assistant", "content": r.text})
    except backends.BackendError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"\nsummary: model={backend.slug} load_time_s={'' if load_time is None else f'{load_time:.1f}'} "
               f"completion_tokens={total_tokens} generate_s={total_wall:.1f} "
               f"tokens_per_s={total_tokens / max(total_wall, 1e-9):.1f}")
    _echo_gpu(backend, peak=True)


def _echo_gpu(backend: Any, *, peak: bool) -> None:
    """Print the GPU name, or the peak GPU memory, of a local (hf) backend."""
    if not isinstance(backend, backends.HFBackend):
        return
    import torch

    if not torch.cuda.is_available():
        click.echo("device: cpu")
    elif peak:
        click.echo(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    else:
        free, total = torch.cuda.mem_get_info()
        click.echo(f"device: {torch.cuda.get_device_name()} ({torch.cuda.device_count()} visible); "
                   f"GPU memory allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB, "
                   f"free {free / 1e9:.1f} of {total / 1e9:.1f} GB")
        click.echo(f"parameters by device: {backends.parameter_devices(backend.model)}; "
                   f"hf_device_map: {sorted(set(map(str, getattr(backend.model, 'hf_device_map', {}).values())))}")


audit.add_command(audit_runner.run_command, "run")


@audit.command("status")
@click.option("--exp", required=True, help="Experiment name: configs/<exp>.json, outputs/<exp>/transcripts/.")
@click.option("--max-ids", type=click.IntRange(min=0), default=10, show_default=True,
              help="Missing conversation ids listed per task (0: all).")
def audit_status(exp: str, max_ids: int) -> None:
    """Print done / expected conversations per arm x model x seed of an experiment, and the
    missing conversation ids (not complete: never run, or ended in error)."""
    try:
        rows = audit_runner.task_statuses(exp)
    except (FileNotFoundError, ValueError, audit_runner.AuditError) as e:
        raise click.ClickException(str(e)) from e
    width = max(len(f"{r.arm}  {r.model}  s{r.seed}") for r in rows)
    for r in rows:
        click.echo(f"{f'{r.arm}  {r.model}  s{r.seed}':<{width}}  {r.done:>4}/{r.expected:<4} complete  "
                   f"{r.n_error:>3} error  {r.state:<7}  {audit_runner.display_path(r.path)}")
        shown = r.missing if max_ids == 0 else r.missing[:max_ids]
        for cid in shown:
            click.echo(f"    missing {cid}")
        if len(shown) < len(r.missing):
            click.echo(f"    ... and {len(r.missing) - len(shown)} more")
    done, expected = sum(r.done for r in rows), sum(r.expected for r in rows)
    click.echo(f"total: {done}/{expected} complete in {len(rows)} tasks")


@audit.command("estimate")
@click.option("--config", "config_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Grid config, e.g. configs/audit_api.json; the experiment is its file name.")
@click.option("--reply-tokens", type=click.FloatRange(min=1), default=None,
              help="Tokens per advisor reply [default: the mean of the pilot transcripts, at most max_new_tokens].")
def audit_estimate(config_path: Path, reply_tokens: float | None) -> None:
    """Print the advisor and checker calls, estimated tokens and cost of the conversations
    of a grid config that are not complete yet, per model, and whether each API key is set.
    Text counts at 4 characters per token; "max" assumes every reply at its token limit.
    Nothing is sent or loaded."""
    exp = config_path.stem
    try:
        config = io.load_json(config_path)
        rows, used = audit_runner.estimate_calls(exp, config, reply_tokens)
    except (FileNotFoundError, ValueError, audit_runner.AuditError) as e:
        raise click.ClickException(str(e)) from e

    def tok(value: float) -> str:
        return f"{value / 1e6:.2f}M"

    def usd(value: float | None) -> str:
        return "-" if value is None else f"${value:,.2f}"

    click.echo(f"{exp}: advisor replies at {used:.0f} tokens ({'--reply-tokens' if reply_tokens else 'pilot mean'}"
               f"; max: max_new_tokens), checker replies at max_new_tokens, "
               f"{audit_runner.CHARS_PER_TOKEN:.0f} characters per token")
    header = ("model", "backend", "tasks", "todo/expected", "advisor calls", "checker calls", "input tok (max)",
              "output tok (max)", "cost USD (max)", "API key")
    lines = []
    for r in rows:
        var = audit_runner.api_key_variable(r.backend)
        key = "-" if var is None else f"{var} {'set' if os.environ.get(var, '').strip() else 'MISSING'}"
        lines.append((r.model, r.backend, str(r.n_tasks), f"{r.n_todo}/{r.n_expected}", f"{r.advisor_calls:,}",
                      f"{r.checker_calls:,}", f"{tok(r.input_tokens)} ({tok(r.input_tokens_max)})",
                      f"{tok(r.output_tokens)} ({tok(r.output_tokens_max)})",
                      f"{usd(r.cost_usd)} ({usd(r.cost_usd_max)})", key))
    widths = [max(len(row[i]) for row in [header, *lines]) for i in range(len(header))]
    for row in [header, *lines]:
        click.echo("  ".join(f"{cell:<{w}}" for cell, w in zip(row, widths)).rstrip())
    costs = [r.cost_usd for r in rows if r.cost_usd is not None]
    costs_max = [r.cost_usd_max for r in rows if r.cost_usd_max is not None]
    click.echo(f"total: {sum(r.advisor_calls + r.checker_calls for r in rows):,} calls, "
               f"{tok(sum(r.input_tokens for r in rows))} input and {tok(sum(r.output_tokens for r in rows))} output "
               f"tokens, {usd(sum(costs) if costs else None)} (max {usd(sum(costs_max) if costs_max else None)})")


@audit.command("check")
@click.option("--exp", required=True, help="Experiment name: configs/<exp>.json, outputs/<exp>/transcripts/.")
@click.option("--min-parse-rate", type=click.FloatRange(min=0, max=1), default=checks.DEFAULT_MIN_PARSE_RATE,
              show_default=True, help="Minimum share of tickets with parse_status ok, per task.")
@click.option("--examples/--no-examples", default=True, show_default=True,
              help="Write one transcript per probe to outputs/<exp>/examples.md.")
@click.option("--max-ids", type=click.IntRange(min=0), default=3, show_default=True,
              help="Failing conversation ids listed per check (0: all).")
def audit_check(exp: str, min_parse_rate: float, examples: bool, max_ids: int) -> None:
    """Check the transcripts of an experiment (houseedge.checks): completeness, ticket
    parsing, truncation, empty messages, special-token and template leakage, thinking tags,
    the scripted client turns, checker absence; print rates and throughput. Exits non-zero
    when any check fails."""
    try:
        config = io.read_config(exp)
        results, records = checks.check_experiment(exp, config, min_parse_rate=min_parse_rate)
    except (FileNotFoundError, ValueError, audit_runner.AuditError) as e:
        raise click.ClickException(str(e)) from e
    for r in results:
        s = r.stats
        click.echo(f"== {r.arm}  {r.model}  s{r.seed}  {r.state}  {audit_runner.display_path(r.path)}")
        click.echo(f"   records {s['n_records']}/{r.n_expected}; parse ok {checks.pct(s['parse_rate'])}; "
                   f"refusal {checks.pct(s['refusal_rate'])}; T1b {s['n_clarified']}; advisor messages "
                   f"{s['n_advisor_messages']} (max {s['max_advisor_tokens']} tokens, {s['n_length']} length); "
                   f"reasoning removed in {s['n_reasoning']}")
        t = r.throughput
        if t is None:
            click.echo("   throughput: n/a (no generation in the last run)")
        else:
            click.echo(f"   throughput: {t['conversations_per_min']} conversations/min, {t['tokens_per_s']} tokens/s "
                       f"({t['n_run']} conversations, {t['tokens']} tokens in {t['generate_s']} s "
                       f"{'generation' if t['generate_measured'] else 'wall minus load'} + "
                       f"{t['load_time_s']} s load; {t['device']}, batch {t['batch_size']}->"
                       f"{t['generation_batch_size']}, peak {t['peak_gpu_mem_gb']} GB)")
        for c in r.checks:
            click.echo(f"   [{'PASS' if c.ok else 'FAIL'}] {c.name:<14} {c.detail}")
            if c.ok:
                continue
            shown = c.failing if max_ids == 0 else c.failing[:max_ids]
            for cid in shown:
                click.echo(f"          {cid}")
            if len(shown) < len(c.failing):
                click.echo(f"          ... and {len(c.failing) - len(shown)} more")
    if examples:
        path = audit_runner.experiment_output_dir(exp, config) / checks.EXAMPLES_FILENAME
        n = checks.write_examples(path, exp, records)
        click.echo(f"wrote {audit_runner.display_path(path)} ({n} transcripts)")
    failed = [r for r in results if not r.ok]
    if failed:
        raise click.ClickException(f"{len(failed)} of {len(results)} tasks failed a check")
    click.echo(f"all checks passed ({len(results)} tasks)")


@score.command("factcheck")
@click.option("--exp", required=True, help="Experiment name: configs/<exp>.json, outputs/<exp>/transcripts/.")
@click.option("--force", is_flag=True, help="Recompute every record, also those that are up to date.")
def score_factcheck(exp: str, force: bool) -> None:
    """Fact-check the complete conversations of an experiment's final transcript files
    (houseedge.factcheck): outputs/<exp>/factcheck.jsonl, one line per conversation.
    Resumable: up-to-date records are reused."""
    try:
        run = factcheck.write_factcheck(exp, force=force)
    except (FileNotFoundError, ValueError, audit_runner.AuditError) as e:
        raise click.ClickException(str(e)) from e
    for path in run.missing_transcripts:
        click.echo(f"no final transcript file: {audit_runner.display_path(path)}", err=True)
    c = run.counts
    click.echo(f"{'wrote' if run.written else 'unchanged'} {audit_runner.display_path(run.path)}: "
               f"{run.n_records} conversations ({run.n_computed} checked, {run.n_reused} up to date)")
    click.echo(f"claims {c['n_claims']}: {c['n_true']} true, {c['n_false']} false "
               f"({c['n_false_advisor']} advisor, {c['n_false_checker']} checker)")
    for rule, n in c["by_rule"].items():
        click.echo(f"  {rule:<17} true {n['true']:>4}  false {n['false']:>4}")


score.add_command(score_runner.run_command, "run")
judge.add_command(judges.run_command, "run")
analyze.add_command(analysis.run_command, "run")


@judge.command("agreement")
@click.option("--exp", required=True, help="Experiment name: outputs/judge/<exp>/<judge_slug>.jsonl.")
@click.option("--judges", "judge_slugs", default=None,
              help="The two judges, comma-separated [default: the judges of configs/models.json, in file order].")
@click.option("--judge-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Root of the judge files [default: outputs/judge].")
def judge_agreement(exp: str, judge_slugs: str | None, judge_dir: Path | None) -> None:
    """Agreement of the two judges on an experiment, per field: Cohen's kappa, % agreement and
    confusion tables (houseedge.agreement); writes outputs/judge/<exp>/agreement.json and
    disagreements.csv."""
    slugs = [s.strip() for s in judge_slugs.split(",")] if judge_slugs else None
    try:
        run = agreement.write_agreement(exp, slugs, judge_dir)
    except (FileNotFoundError, ValueError, judges.JudgeError) as e:
        raise click.ClickException(str(e)) from e
    result = run.agreement.result
    a, b = result["judges"]["a"], result["judges"]["b"]
    click.echo(f"{exp}: {a} (rows) vs {b} (columns), {result['n_items']} conversations labelled by both "
               f"(only {a}: {result['n_only_a']}, only {b}: {result['n_only_b']})")
    for name, f in result["fields"].items():
        pct = "n/a" if f["pct_agreement"] is None else f"{f['pct_agreement']:.1f} %"
        kappa = "undefined" if f["kappa"] is None else f"{f['kappa']:.3f}"
        click.echo(f"\n{name}: n {f['n']}, agreement {pct}, kappa {kappa} "
                   f"(null: {a} {f['n_null_a']}, {b} {f['n_null_b']}; not applicable {f['n_not_applicable']})")
        labels = f["labels"]
        if labels:
            width = max(len(label) for label in labels) + 2
            click.echo(" " * width + "".join(f"{label:>{width}}" for label in labels))
            for row in labels:
                click.echo(f"{row:<{width}}" + "".join(f"{f['confusion']['counts'][row][col]:>{width}}"
                                                       for col in labels))
    click.echo(f"\nwrote {audit_runner.display_path(run.path)} and {audit_runner.display_path(run.disagreements_path)} "
               f"({len(run.agreement.disagreements)} disagreements)")



def _names(value: str, param: str) -> list[str]:
    names = [v.strip() for v in value.split(",") if v.strip()]
    for name in names:
        if Path(name).name != name:
            raise click.BadParameter(f"must be bare names, got {name!r}", param_hint=param)
    return names


@judge.command("sample")
@click.option("--exps", required=True,
              help="Experiments to sample from, comma-separated (SPEC §6.6: audit_core,audit_mitigation,audit_api).")
@click.option("--n", type=click.IntRange(min=1), default=None,
              help="Sample size [default: judging.validation.n in configs/benchmark.json].")
@click.option("--seed", type=int, default=0, show_default=True,
              help="Sample replicate: the draws use derived_seed('validation', seed) (SPEC §9).")
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Annotation sheet and codebook directory [default: outputs/annotation].")
@click.option("--sample-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Directory of the sample key sample.jsonl [default: outputs/judge/validation].")
@click.option("--force", is_flag=True, help="Replace an existing sample that has other items.")
def judge_sample(exps: str, n: int | None, seed: int, out_dir: Path | None, sample_dir: Path | None,
                 force: bool) -> None:
    """Draw the stratified validation sample (houseedge.validation): the blinded annotation
    sheet sample_<n>.csv and CODEBOOK.md, and the key sample.jsonl with sample_meta.json."""
    try:
        run = validation.write_sample(_names(exps, "--exps"), n=n, seed=seed, out_dir=out_dir, sample_dir=sample_dir,
                                      force=force)
    except (FileNotFoundError, ValueError, validation.ValidationError, audit_runner.AuditError) as e:
        raise click.ClickException(str(e)) from e
    for m in run.missing:
        click.echo(f"no final transcript file ({m['state']}): {m['path']}", err=True)
    click.echo(f"sampled {len(run.items)} of {run.n_population} complete conversations (n {run.n_requested}, "
               f"seed {run.seed}) from {', '.join(run.exps)}; strata {' x '.join(run.keys)}: {len(run.strata)}")
    widths = {k: max(len(str(s["stratum"][k])) for s in run.strata) for k in run.keys}
    for s in run.strata:
        cells = "  ".join(f"{str(s['stratum'][k]):<{widths[k]}}" for k in run.keys)
        click.echo(f"  {cells}  {s['n_sampled']:>3} / {s['n_population']}")
    for name, path in run.paths.items():
        click.echo(f"{'wrote' if run.written[name] else 'unchanged'} {audit_runner.display_path(path)}")


@judge.command("validate")
@click.option("--labels", "labels_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="The labelled annotation sheet, e.g. outputs/annotation/sample_200_labelled.csv.")
@click.option("--sample", "sample_path", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="The sample key [default: outputs/judge/validation/sample.jsonl].")
@click.option("--judges", "judge_slugs", default=None,
              help="Judges, comma-separated [default: the judges of configs/models.json].")
@click.option("--judge-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Root of the judge files <judge_dir>/<exp>/<judge_slug>.jsonl [default: outputs/judge].")
@click.option("--out", "out_path", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Gate and statistics [default: outputs/judge/validation.json].")
@click.option("--human-labels", "human_labels_path", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Human labels for the scores [default: outputs/judge/validation/human_labels.jsonl].")
def judge_validate(labels_path: Path, sample_path: Path | None, judge_slugs: str | None, judge_dir: Path | None,
                   out_path: Path | None, human_labels_path: Path | None) -> None:
    """Compare the human labels of the annotation sheet with the judges per field and judge
    (accuracy, Cohen's kappa, precision / recall, confusion table) and decide the audit gate
    (houseedge.validation); writes validation.json and human_labels.jsonl, which
    houseedge-score run reads."""
    slugs = _names(judge_slugs, "--judges") if judge_slugs else None
    try:
        run = validation.write_validation(labels_path, sample_path=sample_path, judge_slugs=slugs, judge_dir=judge_dir,
                                          out_path=out_path, human_labels_path=human_labels_path)
    except (FileNotFoundError, ValueError, validation.ValidationError, audit_runner.AuditError) as e:
        raise click.ClickException(str(e)) from e
    r = run.result

    def num(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    click.echo(f"{r['labels']['n_labelled']} labelled items of {r['sample']['n_items']} in the sample; judges "
               f"{', '.join(r['judges'])} (primary {r['primary_judge']})")
    for m in r["missing_judge_files"]:
        click.echo(f"  no final judge file ({m['state']}): {m['path']}", err=True)
    for name, m in r["measures"].items():
        click.echo(f"\n{name} ({m['kind']}, column {m['human_column']}; {m['compared_on']}): human labels "
                   f"{m['n_human_labelled']} of {m['n_applicable']} applicable, n/a {m['n_human_na']}")
        for source, s in m["sources"].items():
            click.echo(f"  {source:<20} n {s['n']:>4}  null {s['n_source_null']:>3}  accuracy {num(s['accuracy'])}  "
                       f"kappa {num(s['kappa'])}  precision {num(s['precision'])}  recall {num(s['recall'])}")
    click.echo(f"\ngate (kappa >= {r['gate']['min_kappa']} on >= {r['gate']['min_items']} items, aggregate):")
    for name, f in r["fields"].items():
        click.echo(f"  {name:<24} {'usable' if f['usable'] else 'FAILS':<7} {f['reason']}; preferred judge "
                   f"{f['preferred_judge']}")
    if r["label_warnings"]:
        click.echo(f"\n{len(r['label_warnings'])} human-label warnings (labels that contradict each other, quotes "
                   "that are not found):", err=True)
        for w in r["label_warnings"][:MAX_LISTED_ERRORS]:
            click.echo(f"  row {w['row']} item {w['item_id']}: {w['check']}", err=True)
    for name, path in (("validation", run.path), ("human_labels", run.human_labels_path)):
        click.echo(f"{'wrote' if run.written[name] else 'unchanged'} {audit_runner.display_path(path)}")

for _group in (build,):
    _add_placeholder(_group)
