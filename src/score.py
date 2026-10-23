"""Entry point of the scoring step (jobs/05_score.sbatch runs `houseedge-score run`).

    python src/score.py --exps pilot,audit_core

The command is houseedge.score.run_command, which `houseedge-score run` also exposes.
"""

from houseedge.score import run_command

if __name__ == "__main__":
    run_command()
