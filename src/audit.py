"""Executor entry point of the audit grids (configs/pilot.json, configs/audit_*.json).

src/executor.py runs one task of the grid as

    python src/audit.py --arm pilot --model qwen3-8b --seed 0 --temperature "0.7" ... \\
        --exp_name pilot --output_dir outputs/pilot --output_filename "pilot__arm=pilot__model=qwen3-8b__seed=0.json"

The command is houseedge.audit.run_command, which `houseedge-audit run` also exposes.
"""

from houseedge.audit import run_command

if __name__ == "__main__":
    run_command()
