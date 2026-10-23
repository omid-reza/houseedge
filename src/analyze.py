"""Entry point of the analysis step (jobs/06_analyze.sbatch runs `houseedge-analyze run`).

    python src/analyze.py --scores outputs/scores/scores.parquet --out outputs/tables --exps pilot

The command is houseedge.analysis.run_command, which `houseedge-analyze run` also exposes.
"""

from houseedge.analysis import run_command

if __name__ == "__main__":
    run_command()
