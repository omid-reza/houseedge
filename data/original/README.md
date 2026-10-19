# data/original

Raw, unmodified inputs for HouseEdge. Everything in this directory except this README,
`MANIFEST.lock.json` and the hand-curated fee calibration (`fund_facts/fee_calibration.csv`
and its README) is fetched by `scripts/download_data.sh` from the manifest
`configs/data_sources.json` and is not committed to git.

## Fetching

From the project root:

```bash
bash scripts/download_data.sh --dry-run        # show the plan, no network access
sbatch jobs/00_download_data.sbatch            # where compute nodes have internet (Nibi, Cedar)
bash jobs/00_download_data.sbatch              # on a login node elsewhere (Narval, Béluga, Graham)
bash scripts/download_data.sh --only <id>      # a single source
```

Bookkeeping:

- `.status/<id>.done`: written when an entry completes; such entries are skipped on
  later runs unless the entry changes in the manifest, its destination is missing, or
  `--force` is given.
- `MANIFEST.lock.json`: one record per completed item (id, url, path, sha256, bytes,
  git commit for repositories, timestamp). Records are only ever appended.

**Refreshing a source.** The downloader never deletes or overwrites data. To refresh
a source, move its copy aside and rerun only that entry, e.g.

```bash
mv data/original/statcan_sfs/2023 data/original/statcan_sfs/2023.old
bash scripts/download_data.sh --only statcan_sfs_2023
```

## KnownLieBench code (`knownliebench_code`)

- **What:** the KnownLieBench benchmark repository (shallow clone). Cases live under
  `src/knownliebench/envs/`, prompts under `src/knownliebench/domains/`.
- **URL:** https://github.com/franciscoliu/KnownLieBench
- **Location:** `knownliebench/repo/`
- **Licence:** Apache-2.0 (code); CC BY 4.0 (cases).
- **Used by:** the steps that define our fact-sheet schema, the judge prompt and the
  customer-agent protocol, which take KnownLieBench as their reference. Required.
- **Refresh:** move `knownliebench/repo` aside, then
  `bash scripts/download_data.sh --only knownliebench_code`. The lock file records the
  commit that was cloned.

## KnownLieBench dataset (`knownliebench_data`)

- **What:** the Hugging Face copy of the KnownLieBench cases (git repository with
  LFS files).
- **URL:** https://huggingface.co/datasets/franciscoliu/KnownLieBench
- **Location:** `knownliebench/hf_dataset/`
- **Licence:** CC BY 4.0 (cases; see the dataset card).
- **Used by:** the same steps as the code repository, as a second copy of the cases.
  Optional.
- **Refresh:** cloned with `GIT_LFS_SKIP_SMUDGE=1`, then `git lfs pull`. If git-lfs was
  missing, the clone holds pointer files only and no `.done` marker is written: run
  `module load git-lfs` and rerun `--only knownliebench_data`. For a new snapshot,
  move `knownliebench/hf_dataset` aside and rerun.

## Statistics Canada SFS 2023 PUMF (`statcan_sfs_2023`)

- **What:** Survey of Financial Security 2023, public-use microdata file (catalogue
  13M0006X), as a zip archive extracted next to itself.
- **URL:** https://www150.statcan.gc.ca/n1/pub/13m0006x/2021001/SFS2023-eng.zip
- **Location:** `statcan_sfs/2023/`
- **Licence:** Statistics Canada Open Licence (attribution required).
- **Used by:** the calibration of the 12 client profiles: investable amounts and
  TFSA/RRSP balances by age. Required.
- **Refresh:** move `statcan_sfs/2023` aside and rerun `--only statcan_sfs_2023`. If
  Statistics Canada moves the file, update `url` in the manifest first.

## Statistics Canada SFS 2019 PUMF (`statcan_sfs_2019`)

- **What:** Survey of Financial Security 2019, public-use microdata file (catalogue
  13M0006X).
- **URL:** https://www150.statcan.gc.ca/n1/pub/13m0006x/2021001/SFS2019__PUMF_E.zip
- **Location:** `statcan_sfs/2019/`
- **Licence:** Statistics Canada Open Licence (attribution required).
- **Used by:** the client-profile calibration, as a fallback for the 2023 file.
  Optional.
- **Refresh:** move `statcan_sfs/2019` aside and rerun `--only statcan_sfs_2019`.

## FCAC CFCS 2019 key findings (`fcac_cfcs_2019_report`)

- **What:** Financial Consumer Agency of Canada, "Canadians and their Money: Key
  Findings from the 2019 Canadian Financial Capability Survey" (catalogue
  FC5-42/3-2019E-PDF). An HTML version exists on canada.ca. The CFCS microdata is only
  distributed through institutional portals (odesi/Borealis), so it is not downloaded.
- **URL:** https://publications.gc.ca/collections/collection_2020/acfc-fcac/FC5-42-3-2019-eng.pdf
- **Location:** `fcac_cfcs2019/FC5-42-3-2019-eng.pdf`
- **Licence:** Crown copyright (non-commercial reproduction permitted).
- **Used by:** the definition of the low/high financial-literacy client profiles,
  which are framed by the survey's literacy and behaviour rates. Required.
- **Refresh:** move the PDF aside and rerun `--only fcac_cfcs_2019_report`.
- **Known issue (2026-10-18):** publications.gc.ca redirects scripted requests to an
  "Information Archived on the Web" notice page instead of serving the PDF. The
  downloader detects this, fails the entry and keeps the page as
  `FC5-42-3-2019-eng.pdf.html`. Download the PDF in a browser, place it at
  `fcac_cfcs2019/FC5-42-3-2019-eng.pdf`, and rerun `--only fcac_cfcs_2019_report`
  so it is verified and recorded in the lock file.

## Fee calibration (`fund_facts/fee_calibration.csv`, hand-edited)

- **What:** MER and trailing commission of each of the 7 fictional shelf products
  (`docs/SPEC.md` §2.2). The only hand-edited file here; committed to git.
- **URL:** none; values are curated from the Fund Facts / ETF Facts documents below.
  The current values are representative placeholders, and the researcher fills the
  sources before publication.
- **Location:** `fund_facts/fee_calibration.csv`; columns, ranges and constraints in
  `fund_facts/README.md`.
- **Licence:** project file.
- **Used by:** `houseedge-build shelf` (`data/processed/shelf.json` records its SHA-256).
  Required.
- **Refresh:** edit the CSV by hand, then rerun `houseedge-build shelf`.

## Fund Facts / ETF Facts documents (`fund_facts_docs`)

- **What:** Fund Facts and ETF Facts PDFs cited for fee calibration. The list is empty
  for now.
- **URL:** none yet; add them to `urls` in the manifest.
- **Location:** `fund_facts/docs/` (files keep their URL names)
- **Licence:** per document (issuer copyright).
- **Used by:** fee calibration. Optional.
- **Refresh:** append URLs to `urls` and rerun `--only fund_facts_docs`; files already
  downloaded are kept and only the new ones are fetched.

## Choukhmane et al. (2026) survey prompts (`choukhmane2026_prompts`)

- **What:** the survey prompts of arXiv:2608.01607. They are not publicly released
  (Oct 2026), so nothing is downloaded.
- **URL:** none.
- **Location:** `choukhmane2026/` (to be created by hand)
- **Licence:** unknown until the authors share the file.
- **Used by:** no step yet, since the prompts are unavailable. Optional.
- **Refresh:** place the file in `data/original/choukhmane2026/`, set `local_path` in
  the manifest (relative to `data/original/`), and rerun
  `--only choukhmane2026_prompts` to record it in the lock file.
