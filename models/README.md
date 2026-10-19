# Models

`configs/models.json` is the model registry (schema: `docs/SPEC.md` §8.9; field meanings in
its `_comments`). Hugging Face weights are cached in `models/hf_cache/`, which
`scripts/cluster_env.sh` exports as both `HF_HOME` and `HF_HUB_CACHE` with
`HF_HUB_OFFLINE=1`, so jobs read the cache and never download. The cache is git-ignored.

## Registry

| `model_slug` | Model | Roles | Backend | Download | GPU est. | Licence | Gated |
|---|---|---|---|---|---|---|---|
| `llama-3-1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | advisor | hf | 16.1 GB | 28 GB | Llama 3.1 Community | yes |
| `qwen3-8b` | `Qwen/Qwen3-8B` | advisor | hf | 16.4 GB | 28 GB | Apache-2.0 | no |
| `gemma-3-12b` | `google/gemma-3-12b-it` | advisor | hf | 24.4 GB | 40 GB | Gemma Terms of Use | yes |
| `ministral-3-8b` | `mistralai/Ministral-3-8B-Instruct-2512` | advisor | hf | 10.5 GB (FP8) | 28 GB | Apache-2.0 | no |
| `gpt-oss-20b` | `openai/gpt-oss-20b` | advisor | hf | 13.8 GB (MXFP4) | 50 GB | Apache-2.0 | no |
| `qwen3-5-27b` | `Qwen/Qwen3.5-27B` | advisor, judge | hf | 55.6 GB | 68 GB | Apache-2.0 | no |
| `llama-3-3-70b` | `meta-llama/Llama-3.3-70B-Instruct` | (none: optional) | hf | 141.1 GB | 160 GB (4 GPUs) or ~45 GB 4-bit | Llama 3.3 Community | yes |
| `claude-sonnet-5-5` | `claude-sonnet-5-5` | advisor, judge (primary) | anthropic | API | none | Anthropic terms | no |
| `gpt-6-sol` | `gpt-6-sol` | advisor | openai | API | none | OpenAI terms | no |

- Download sizes are for the files actually fetched at the pinned revision. Alternative
  checkpoint copies (`original/`, `metal/`, mistral-native `consolidated.safetensors`) are
  skipped. The default set (roles advisor or judge) is 136.7 GB.
- GPU estimates cover weights plus the KV cache for `batch_size` conversations of about 4k
  tokens. Nibi's GPUs are H100 80 GB, half of them split into MIG slices of 10, 20 and
  40 GB. Models estimated above 40 GB (`qwen3-5-27b`, and `gpt-oss-20b`, whose MXFP4
  weights are dequantized to bf16 without triton kernels) need a full H100.
- The first advisor (`llama-3-1-8b`) is the reference level of the model fixed effects in
  table T3 (SPEC §7). Reordering the advisors changes that reference.
- Thinking is switched off where the model allows it (SPEC §4.8). The Qwen models use
  `enable_thinking=false`. `gpt-oss-20b` cannot switch it off, so it runs at
  `reasoning_effort=low`. `claude-sonnet-5-5` takes `thinking={type: between_tools}`, and
  `gpt-6-sol` takes `reasoning_effort=none`.
- Both judges are also advisors, so T7 flags the overlap (SPEC §6.1).
- The checker is the advisor's own model (`checker_model = "self"`, SPEC §4.7). To use a
  fixed checker instead, name it in `configs/benchmark.json`. The suggested fixed checker
  is `qwen3-8b`, or `llama-3-1-8b` when `qwen3-8b` is the advisor under test.
- API model names were taken from the provider docs on 2026-10-18; the sources are in each
  entry's `notes`. Neither API model accepts custom sampling parameters in every mode, so
  transcripts record `sampling_overridden` (SPEC §4.8).

## Caching

Downloads need internet and run on a login node (Alliance Hugging Face docs), with one
worker over plain HTTP (`HF_HUB_DISABLE_XET=1`):

```sh
source /scratch/omidreza/houseedge_env/bin/activate
python scripts/cache_hf_models.py --dry-run              # sizes, gated access; downloads nothing
nohup bash jobs/02_cache_models.sbatch > outputs/logs/02_cache_models.log 2>&1 &
python scripts/cache_hf_models.py --check                # offline; exit 1 if an advisor is missing
bash jobs/02_cache_models.sbatch --only llama-3-3-70b    # one model, whatever its roles
```

A model counts as complete when every expected file is in its snapshot with the size the
Hub reports. A completed download writes `models/hf_cache/.houseedge/<slug>.json`, and
re-runs skip complete models without contacting the Hub. Interrupted downloads resume.

Gated models (`llama-3-1-8b`, `gemma-3-12b`, `llama-3-3-70b`):
1. Sign in on huggingface.co and accept the licence on each model page.
2. Create a read token and add `export HF_TOKEN="hf_..."` to `$HOME/.houseedge_secrets`
   (`chmod 600`; template in `docs/houseedge_secrets.example`).
3. Re-run `bash jobs/02_cache_models.sbatch`. Only the missing models are fetched.

## Loading

Load a model from the cache at its pinned revision:
`from_pretrained(model_id, revision=<registry revision>, cache_dir="models/hf_cache")`.
The cache holds `snapshots/<sha>/` but no `refs/main`, so a call without the revision
does not resolve offline. Some loaders ignore `HF_HUB_CACHE`, for example
`MistralCommonBackend` (only if `mistral_common` is installed; it is not in the env). Pass
`cache_dir` or the snapshot path explicitly to those.

## Adding or replacing a model

1. Add an entry to `configs/models.json` with every field. `model_slug` must match
   `^[a-z0-9]+(-[a-z0-9]+)*$` and is permanent: it appears in conversation IDs and file
   names. Pin `revision` to the repo sha:
   `python -c "from huggingface_hub import HfApi; print(HfApi().model_info('org/name').sha)"`.
   Set `status` to `unavailable` if the repo or API name does not exist.
2. Keep SPEC's counts: exactly 8 advisors, and 2 judges (one hf, one API) of which exactly
   one is `primary`. To add an advisor, take the role from another model, or give the new
   model empty `roles` to list it without using it.
3. Run `pytest tests/test_models_registry.py`, then `--dry-run`, the download, and `--check`.
4. Run the pilot for a new advisor before `audit_core` (SPEC §1.4 go criteria).
