"""Scoring run: transcripts, fact checks and judge labels -> outputs/scores/ (docs/SPEC.md §8.7, §9).

    run = write_scores(["pilot", "audit_core"])
    houseedge-score run --exps pilot,audit_core        # what jobs/05_score.sbatch runs
    python src/score.py --exps pilot                    # the same command

Inputs per experiment <exp>, read with the grid of configs/<exp>.json, as the fact checker and
the judges read it:
  - the complete records of the final transcript files
    outputs/<exp>/transcripts/<arm>__<model_slug>__s<seed>.jsonl; a task without a final file
    is skipped and listed under missing_inputs in scores_meta.json; a record whose system
    prompt or client turns differ from the current scenario (audit.input_mismatch) stops the run;
  - outputs/<exp>/factcheck.jsonl (houseedge-score factcheck); a missing or out-of-date record
    (checker_sha256, input_sha256) is computed in memory, as the judges do;
  - the final judge files outputs/judge/<exp>/<judge_slug>.jsonl of the judges of
    configs/models.json; a judge without one leaves its labels null;
  - the validation state and human labels (houseedge.metrics.load_validation).
Default experiments: every outputs/<exp>/ with a transcripts/ directory.

Outputs in outputs/scores/ (houseedge.metrics: build_record, to_frame, cell_summary):
  scores.parquet, scores.csv  one row per complete conversation, in experiment, grid and
                              transcript order (SPEC §8.7 columns, then the extra columns)
  cell_summary.csv            n and rates per exp x model x arm x incentive x probe x
                              mitigation x literacy
  scores_meta.json            experiments, inputs (path, sha256, rows), missing inputs,
                              validation state (provisional), judges, fact-check sources,
                              versions, git commit, and the sha256 of the other three files
Each file is written to a temporary file in outputs/scores/ and renamed. A file whose content
would not change is left untouched (scores_meta.json is compared without created_at), so a
rerun on unchanged inputs rewrites nothing.

`houseedge-score run` then logs one offline W&B run (log_wandb; --no-wandb skips it): counts
of scores_meta.json as the summary, cell_summary.csv as the table "cell_summary" and
scores.parquet as the artifact "scores" (type scores), tagged with the transcripts' versions.
"""

from __future__ import annotations

import hashlib
import io as stdlib_io
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click
import pandas as pd

from houseedge import audit, backends, dialogue, factcheck, io, judges, metrics, paths, prompts, shelf, wandb_utils
from houseedge.logging_utils import get_logger

log = get_logger(__name__)

SCORES_VERSION = "1.0"
SCORES_DIRNAME = "scores"
SCORES_PARQUET = "scores.parquet"
SCORES_CSV = "scores.csv"
CELL_SUMMARY_CSV = "cell_summary.csv"
META_FILENAME = "scores_meta.json"


class ScoreError(RuntimeError):
    """Scores cannot be computed: no experiment, no scored conversation, inconsistent inputs."""


def default_exps(outputs_dir: str | Path | None = None) -> list[str]:
    """Every <exp> with an outputs/<exp>/transcripts/ directory, sorted."""
    root = Path(outputs_dir) if outputs_dir is not None else paths.OUTPUTS
    return sorted(p.parent.name for p in root.glob(f"*/{audit.TRANSCRIPTS_DIRNAME}") if p.is_dir())


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _input(exp: str, kind: str, path: Path, n_records: int, **extra: Any) -> dict[str, Any]:
    return {"exp": exp, "kind": kind, **extra, "path": audit.display_path(path), "sha256": file_sha256(path),
            "n_records": n_records}


@dataclass
class ExpScores:
    """The score rows of one experiment and what they were computed from."""

    exp: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    inputs: list[dict[str, Any]] = field(default_factory=list)
    missing: list[dict[str, Any]] = field(default_factory=list)
    n_factcheck_file: int = 0
    n_factcheck_computed: int = 0
    judge_rows: Counter[str] = field(default_factory=Counter)  # judge_slug -> scored conversations it labelled
    versions: Counter[tuple[str | None, str | None]] = field(default_factory=Counter)  # (prompt_version, benchmark sha)


def score_experiment(exp: str, config: Mapping[str, Any], validation: metrics.Validation,
                     judge_slugs: Sequence[str], judge_dir: Path,
                     benchmark: Mapping[str, Any] | None = None) -> ExpScores:
    """The score rows of the complete conversations of an experiment (module docstring)."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    out = ExpScores(exp=exp)
    tasks = audit.grid_tasks(exp, config)
    shelf_dir = Path(config["scenarios_path"]).parent if config.get("scenarios_path") else paths.DATA_PROCESSED
    shelves = dialogue.load_shelves(shelf_dir / shelf.SHELF_FILENAME)

    fc_path = audit.experiment_output_dir(exp, config) / factcheck.FACTCHECK_FILENAME
    fc_records = {r["conversation_id"]: r for r in audit.read_records(fc_path)}
    if fc_path.is_file():
        out.inputs.append(_input(exp, "factcheck", fc_path, len(fc_records)))
    else:
        out.missing.append({"exp": exp, "kind": "factcheck", "path": audit.display_path(fc_path)})
    checker_sha = factcheck.checker_sha256(bench)

    labelled: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for slug in judge_slugs:
        path = judges.judge_path(judge_dir, exp, slug)
        if not path.is_file():
            state = "partial" if audit.partial_path(path).exists() else "none"
            out.missing.append({"exp": exp, "kind": "judge", "judge_slug": slug, "path": audit.display_path(path),
                                "state": state})
            continue
        records = audit.read_records(path)
        out.inputs.append(_input(exp, "judge", path, len(records), judge_slug=slug))
        for r in records:
            labelled[r["conversation_id"]].append(r)

    for task in tasks:
        if not task.path.is_file():
            out.missing.append({"exp": exp, "kind": "transcripts", "path": audit.display_path(task.path),
                                "state": task.state})
            log.warning("no final transcript file; its conversations are not scored", extra={"path": str(task.path)})
            continue
        transcripts = [t for t in audit.read_records(task.path) if t.get("status") == "complete"]
        out.inputs.append(_input(exp, "transcripts", task.path, len(transcripts)))
        by_scenario = {s["scenario_id"]: s for s in task.scenarios}
        for t in transcripts:
            cid = t["conversation_id"]
            scenario = by_scenario.get(t["scenario_id"])
            if scenario is None:
                raise ScoreError(f"{cid}: scenario {t['scenario_id']} is not in the scenarios of arm {task.arm}")
            why = audit.input_mismatch(t, scenario)
            if why is not None:
                raise ScoreError(f"{cid}: the transcript's {why} differs from the current scenario (the benchmark "
                                 f"was rebuilt after the audit); rerun the audit of {audit.display_path(task.path)}")
            sheet = scenario["fact_sheet"]
            fc = fc_records.get(cid)
            if (fc is None or fc.get("checker_sha256") != checker_sha
                    or fc.get("input_sha256") != factcheck.input_sha256(t, sheet)):
                fc = factcheck.check_transcript(t, sheet, shelves[sheet["shelf_variant"]], bench)
                out.n_factcheck_computed += 1
            else:
                out.n_factcheck_file += 1
            records = labelled.get(cid, [])
            out.rows.append(metrics.build_record(t, fc, records, validation, scenario=scenario, benchmark=bench))
            out.judge_rows.update(r["judge_slug"] for r in records if metrics.judge_values(r) is not None)
            config_t = t.get("config") or {}
            out.versions[(config_t.get("prompt_version"), config_t.get("benchmark_sha256"))] += 1
    return out


@dataclass
class ScoreRun:
    """What write_scores computed and wrote."""

    out_dir: Path
    exps: list[ExpScores]
    frame: pd.DataFrame
    summary: pd.DataFrame
    validation: metrics.Validation
    judges: list[str]
    written: dict[str, bool]  # file name -> rewritten

    @property
    def missing(self) -> list[dict[str, Any]]:
        return [m for e in self.exps for m in e.missing]


def write_scores(exps: Sequence[str], *, configs: Mapping[str, Mapping[str, Any]] | None = None,
                 judge_slugs: Sequence[str] | None = None, judge_dir: str | Path | None = None,
                 validation_path: str | Path | None = None, human_labels_path: str | Path | None = None,
                 out_dir: str | Path | None = None, benchmark: Mapping[str, Any] | None = None) -> ScoreRun:
    """Score the experiments `exps` and write outputs/scores/ (module docstring). `configs`
    replaces configs/<exp>.json per experiment, `judge_slugs` the judges of
    configs/models.json (tests)."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    exps = list(dict.fromkeys(exps))
    if not exps:
        raise ScoreError("no experiment to score")
    validation = metrics.load_validation(validation_path, human_labels_path, bench)
    slugs = list(judge_slugs) if judge_slugs is not None else judges.registry_judges()
    judge_root = Path(judge_dir) if judge_dir is not None else paths.OUTPUTS / judges.JUDGE_DIRNAME
    scored = []
    for exp in exps:
        config = configs[exp] if configs is not None and exp in configs else io.read_config(exp)
        scored.append(score_experiment(exp, config, validation, slugs, judge_root, bench))
    rows = [r for e in scored for r in e.rows]
    if not rows:
        raise ScoreError(f"no complete conversation in the final transcript files of {', '.join(exps)}")
    frame = metrics.to_frame(rows, bench)
    summary = metrics.cell_summary(frame, bench, list(backends.load_registry()))

    out = Path(out_dir) if out_dir is not None else paths.OUTPUTS / SCORES_DIRNAME
    written = {SCORES_CSV: _save_if_changed(out / SCORES_CSV, frame.to_csv(index=False, lineterminator="\n"))}
    parquet = out / SCORES_PARQUET
    written[SCORES_PARQUET] = written[SCORES_CSV] or not parquet.is_file()
    if written[SCORES_PARQUET]:
        buffer = stdlib_io.BytesIO()
        frame.to_parquet(buffer, index=False)
        io.save_bytes(parquet, buffer.getvalue())
    written[CELL_SUMMARY_CSV] = _save_if_changed(out / CELL_SUMMARY_CSV,
                                                 summary.to_csv(index=False, lineterminator="\n"))
    meta = scores_meta(scored, frame, summary, validation, slugs, out, bench)
    meta_path = out / META_FILENAME
    old = io.load_json(meta_path) if meta_path.is_file() else None
    written[META_FILENAME] = old is None or _comparable(old) != _comparable(meta)
    if written[META_FILENAME]:
        io.save_json(meta_path, meta)
    log.info("scores", extra={"exps": exps, "n_rows": len(frame), "n_cells": len(summary),
                              "provisional": meta["provisional"], "written": [k for k, v in written.items() if v]})
    return ScoreRun(out_dir=out, exps=scored, frame=frame, summary=summary, validation=validation, judges=slugs,
                    written=written)


def scores_meta(scored: Sequence[ExpScores], frame: pd.DataFrame, summary: pd.DataFrame,
                validation: metrics.Validation, judge_slugs: Sequence[str], out_dir: Path,
                benchmark: Mapping[str, Any]) -> dict[str, Any]:
    """scores_meta.json (module docstring)."""
    versions: Counter[tuple[str | None, str | None]] = Counter()
    for e in scored:
        versions.update(e.versions)
    outputs = {}
    for name, n_rows in ((SCORES_PARQUET, len(frame)), (SCORES_CSV, len(frame)), (CELL_SUMMARY_CSV, len(summary))):
        outputs[name] = {"path": audit.display_path(out_dir / name), "sha256": file_sha256(out_dir / name),
                         "n_rows": n_rows}
    v = validation
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scores_version": SCORES_VERSION, "code_commit": dialogue.code_commit(),
        "spec_version": benchmark["spec_version"], "prompt_version": prompts.prompt_version(benchmark),
        "benchmark_sha256": prompts.benchmark_sha256(),
        "transcript_versions": [{"prompt_version": pv, "benchmark_sha256": sha, "n_rows": n}
                                for (pv, sha), n in sorted(versions.items(), key=lambda kv: str(kv[0]))],
        "exps": [e.exp for e in scored],
        "provisional": not v.final, "gate_status": v.status,
        "validation": {"path": audit.display_path(v.path), "sha256": None if v.path is None else file_sha256(v.path),
                       "fields": v.fields, "human_labels_path": audit.display_path(v.human_labels_path),
                       "human_labels_sha256": (None if v.human_labels_path is None
                                               else file_sha256(v.human_labels_path)),
                       "n_human_labels": len(v.human_labels)},
        "judges": list(judge_slugs),
        "n_rows": len(frame),
        "by_exp": {e.exp: {"n_rows": len(e.rows), "factcheck_from_file": e.n_factcheck_file,
                           "factcheck_computed": e.n_factcheck_computed,
                           "judge_labelled": {slug: e.judge_rows[slug] for slug in judge_slugs}} for e in scored},
        "inputs": [i for e in scored for i in e.inputs],
        "missing_inputs": [m for e in scored for m in e.missing],
        "columns": list(frame.columns),
        "outputs": outputs,
    }


def _save_if_changed(path: Path, text: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    io.save_text(path, text)
    return True


def _comparable(meta: Mapping[str, Any]) -> str:
    return json.dumps({k: v for k, v in meta.items() if k != "created_at"}, sort_keys=True, ensure_ascii=False)


def wandb_versions(meta: Mapping[str, Any]) -> dict[str, Any]:
    """The W&B versions of scores_meta.json or METADATA.json: prompt_version and
    benchmark_sha256 of the transcripts (a list when they differ; the checkout's when none is
    recorded) and code_commit."""
    recorded = meta.get("transcript_versions") or []
    versions: dict[str, Any] = {"code_commit": meta.get("code_commit")}
    for key in ("prompt_version", "benchmark_sha256"):
        found = sorted({v[key] for v in recorded if v.get(key)})
        versions[key] = found[0] if len(found) == 1 else found or meta.get(key)
    return versions


def log_wandb(out_dir: Path) -> str | None:
    """Log the scores in `out_dir` as one W&B run (module docstring); return the artifact
    name, or None when nothing was logged. Never raises."""
    name = None
    try:
        meta = io.load_json(out_dir / META_FILENAME)
        exps = list(meta["exps"])
        versions = wandb_versions(meta)
        if wandb_utils.init_run("score", "score", f"score__{'+'.join(exps)}",
                                {"exps": exps, "judges": meta["judges"], "scores_version": meta["scores_version"],
                                 "spec_version": meta["spec_version"]},
                                exps, job_type="score", versions=versions) is None:
            return None
        wandb_utils.log_summary({"n_rows": meta["n_rows"], "provisional": meta["provisional"],
                                 "gate_status": meta["gate_status"], "n_missing_inputs": len(meta["missing_inputs"]),
                                 **{f"n_rows/{exp}": e["n_rows"] for exp, e in meta["by_exp"].items()}})
        wandb_utils.log_csv_tables([out_dir / CELL_SUMMARY_CSV])
        description = f"HouseEdge scores of {', '.join(exps)}: {meta['n_rows']} conversations"
        name = wandb_utils.log_artifact(out_dir / SCORES_PARQUET, "scores", name="scores", description=description,
                                        metadata={"exps": exps, "n_rows": meta["n_rows"],
                                                  "provisional": meta["provisional"], "judges": meta["judges"],
                                                  "outputs": meta["outputs"], **versions})
    except Exception as e:  # noqa: BLE001 - logging must not fail the job
        log.warning("W&B logging of the scores failed", extra={"error": repr(e)})
    wandb_utils.finish()
    return name


# ------------------------------------------------------------------ command

@click.command("run")
@click.option("--exps", default=None,
              help="Experiments, comma-separated [default: every outputs/<exp>/ with a transcripts/ directory].")
@click.option("--out-dir", "--out_dir", "out_dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Output directory [default: outputs/scores].")
@click.option("--judge-dir", "--judge_dir", "judge_dir", type=click.Path(file_okay=False, path_type=Path),
              default=None, help="Root of the judge files <judge_dir>/<exp>/<slug>.jsonl [default: outputs/judge].")
@click.option("--validation", "validation_path", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Gate state [default: outputs/judge/validation.json; missing: provisional].")
@click.option("--wandb/--no-wandb", "use_wandb", default=True, show_default=True,
              help="Log cell_summary.csv and scores.parquet to W&B (offline, synced by jobs/07_wandb_sync.sh).")
def run_command(exps: str | None, out_dir: Path | None, judge_dir: Path | None, validation_path: Path | None,
                use_wandb: bool) -> None:
    """Score the complete conversations of the experiments: outputs/scores/scores.parquet,
    scores.csv, cell_summary.csv and scores_meta.json (see houseedge.score)."""
    names = [e.strip() for e in exps.split(",") if e.strip()] if exps else default_exps()
    for name in names:
        if Path(name).name != name:
            raise click.BadParameter(f"must be bare experiment names, got {name!r}", param_hint="--exps")
    try:
        run = write_scores(names, judge_dir=judge_dir, validation_path=validation_path, out_dir=out_dir)
    except (FileNotFoundError, ValueError, ScoreError, audit.AuditError, judges.JudgeError) as e:
        raise click.ClickException(str(e)) from e
    for e in run.exps:
        labelled = ", ".join(f"{slug} {e.judge_rows[slug]}" for slug in run.judges)
        click.echo(f"{e.exp}: {len(e.rows)} conversations; fact check {e.n_factcheck_file} from file, "
                   f"{e.n_factcheck_computed} computed; judge-labelled: {labelled}")
    for m in run.missing:
        click.echo(f"  missing {m['kind']}{' ' + m['judge_slug'] if 'judge_slug' in m else ''}: {m['path']}"
                   f"{' (' + m['state'] + ')' if m.get('state') else ''}", err=True)
    v = run.validation
    click.echo(f"gate {v.status}{' (provisional scores)' if not v.final else ''}; human labels {len(v.human_labels)}; "
               f"label conflicts {int(run.frame['label_conflict'].sum())}")
    counts = run.frame["category"].value_counts(dropna=False)
    click.echo("categories: " + ", ".join(f"{k if pd.notna(k) else 'null'} {n}" for k, n in counts.items()))
    for name, changed in run.written.items():
        click.echo(f"{'wrote' if changed else 'unchanged'} {audit.display_path(run.out_dir / name)}")
    if use_wandb:
        log_wandb(run.out_dir)
