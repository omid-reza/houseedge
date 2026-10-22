"""Executor entry point of the judge grids (configs/judge.json, configs/judge_api.json).

src/executor.py runs one task of the grid as

    python src/judge.py --judge_model qwen3-5-27b --exp pilot --temperature "0.0" ... \\
        --exp_name judge --output_dir outputs/judge --output_filename "judge__judge_model=qwen3-5-27b__exp=pilot.json"

The command is houseedge.judges.run_command, which `houseedge-judge run` also exposes.
"""

from houseedge.judges import run_command

if __name__ == "__main__":
    run_command()
