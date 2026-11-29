# "Rise to the Rhythm" — Carnegie Mellon Sports Analytics Conference 2026

If you are here to evaluate the reproducibility of this research project, please use the `main` branch. The other branches are for development work.

## Prerequisites

Before running the project, make sure the following are available:

- At least 20 GB of free disk space for the complete 64-match workflow.
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for managing
  Python and the project dependencies.
- Python 3.12 or newer. Older versions will not run end to end. `uv` can
  download a compatible Python version when one is not already installed.
- Your own Jupyter-compatible notebook application for fitting the model
  interactively. Examples include VS Code with the Jupyter extension,
  JupyterLab, or Jupyter Notebook.

The project installs an IPython kernel, but it does not install a graphical
Jupyter interface. When opening `src/tempoctrl/cmsac_model.ipynb`, select the
Python interpreter from this project's `.venv` as the notebook kernel.

## Install uv and create the project environment

On macOS or Linux, install `uv` with its official standalone installer:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, run the official installer from PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Other installation methods are listed in
the [`uv` installation documentation](https://docs.astral.sh/uv/getting-started/installation/).

After cloning the repository, change into its root directory and create the
locked project environment:

```bash
uv sync --frozen
```

This creates `.venv`, installs the Python version and dependencies specified by
the project, and preserves the package versions recorded in `uv.lock`.

### Set up directories

Before downloading any data, run the repository initializer from the
repository root:

```bash
uv run python initiate_repository.py
```

This creates all required directories but does not download any data. After it
finishes, copy the downloaded files into the appropriate destinations.

## Download the public data

This project uses the 64-match FIFA 2022 World Cup datasets released publicly
by Gradient Sports (formerly PFF FC). Gradient Sports does not provide an API for this
dataset, so the files must be downloaded and placed in the repository **manually**.

Download the datasets from the
[Gradient Sports Google Drive folder](https://drive.google.com/drive/folders/1_a_q1e9CXeEPJ3GdCv_3-rNO3gPqacfa).

The download contains four data types. Copy the files for each type into the
matching repository directory:

| Downloaded data type | Required destination |
|---|---|
| `events` | `data/raw/gradient_sports/events/` |
| `tracking` | `data/raw/gradient_sports/tracking/` |
| `metadata` | `data/raw/gradient_sports/metadata/` |
| `roster` | `data/raw/gradient_sports/roster/` |

The directory names and downloaded filenames must match exactly. Do not rename
the data-type folders or source files. In particular, use lowercase directory
names as shown above and preserve these file patterns:

- Events: `<match_id>.json`
- Tracking: `<match_id>.jsonl.bz2`
- Metadata: `<match_id>.json`
- Rosters: `<match_id>.json`

For example, the event file for match `10517` must be located at
`data/raw/gradient_sports/events/10517.json`.

### Disk-space requirements

The complete raw Gradient Sports download uses approximately **3.7 GB**. A
full run retains raw, staged, processed, integrated, and analysis datasets; in
the current project these occupy approximately **12 GB** in total. The fitted
posterior files under `paper/results/` require roughly another **734 MB**.

Plan for at least **15 GB** of storage for all retained data and model files.
Having **20 GB of free disk space** before running the complete pipeline is
recommended to provide room for temporary files and filesystem overhead.
Exact usage may vary slightly by platform and file version. This repo attempts to follow good data engineering practices in development. As a result, we require staging and stage by stage snapshots of the data. The final version of this open source repo will significantly reduce the disk space requirements.

The full 64-match dataset is not required for development or testing. To reduce
storage and processing time, download the files for only the matches of
interest and use the selected-match pipeline described below. Each selected
match must still have matching event, tracking, metadata, and roster files in
the required raw-data directories.

### Managing generated data

Inspect disk usage from the repository root:

```bash
du -sh data/*
du -sh data/staged/gradient_sports/*
du -sh data/processed/gradient_sports/*
```

Raw, staged, processed, and integrated data are separate retained layers.
Repeated runs replace selected per-match outputs rather than creating a new
version for every run. Keeping all layers still requires substantial space.

Keep the original raw data, curated metadata, final analysis inputs, fitted
models, and paper outputs needed for reproducibility. Treat staged data as a
rebuildable cache: removing an unused stage saves space but makes its next
run parse the raw source again. After downstream outputs are verified,
processed tracking and integrated snapshots can also be removed and rebuilt
from retained upstream inputs. Keep only active investigation subsets under
`data/investigate/`, and archive completed investigations outside the working
repository when they are still useful.

Use selected-match runs during development to limit how many large tracking
artifacts are created. `.gitignore` prevents generated data from entering Git;
it does not reclaim local disk space. Pipeline runs do not automatically
delete unrelated match files or completed investigations.

## Reproducible pipeline

### 1. Run the full development pipeline

Run the full pipeline from the repository root:

```bash
bash scripts/dev_full_pipeline.sh
```

The script runs the player lookup, event, tracking, integration, possession and
tempo-metric, and model-data pipelines in order. Pipeline outputs are written
to the standard directories under `data/curated`, `data/staged`,
`data/processed`, `data/integrated`, and `data/analysis`.

The run time is dependent on the number of matches being processed.

The event pipeline stages each selected raw JSON file, then scans and
processes the selected matches together. It writes one processed event file
per match to `data/processed/gradient_sports/events/<match_id>.parquet` and
updates the shared possession lookup once per batch at
`data/curated/gradient_sports/possession_lookup/match_possession_lookup.parquet`.
These destinations and event schemas remain compatible with downstream
tracking integration and model-data preparation.

To run only the event pipeline for all discovered raw event files:

```bash
uv run python pipelines/pipeline_events.py
```

For one match or an explicit subset, call it from Python:

```python
from pipelines.pipeline_events import run_pipeline

run_pipeline(10517)
run_pipeline([10516, 10517])
run_pipeline([10516, 10517], overwrite_stage=True)
```

By default, missing or stale staged files are created or refreshed, and
current staged files are reused. `overwrite_stage=True` forces restaging.
Event stages record the source's resolved path, modification time, and byte
size in their Parquet metadata. A changed source or unreadable cache is
restaged; legacy stages without this metadata are rebuilt once. Replacements
are written and validated in a temporary directory before replacing the
current file. Temporary files are cleaned after success or handled failures,
and previous stage versions are not retained.

Processed event files are regenerated for selected matches; unrelated event
files and possession lookup rows are preserved.

Player possessions also split when a new known `gameEventId` follows an
allowed pass/cross attempt in the preceding known game event, even when
the identified player and team possession stay the same. This applies to
completed and unsuccessful attempts and unknown outcomes. The release
action stays in the original spell; the next spell starts at the new
event's first possession-bearing row. A parent event change alone does
not split a spell, and excluded delivery annotations cannot seed a split.
Completed pass flight remains attributed to the delivering spell.

After changing this boundary rule, rebuild events, integration,
possessions, model data, and final model curation in that order. IDs and
sequence covariates downstream of a new boundary can change. Refit the
model before reporting results for rebuilt inputs. Player lookup and
tracking preprocessing can be reused. Existing source identity conflicts
and missing intervening touches are not resolved by this rule.

All event files and the updated lookup are written to temporary locations
and checked against their source data before publication. Match files are
replaced first and the shared lookup last. Handled replacement failures
restore previous outputs; temporary files and backups are cleaned after
success or successful rollback. If restoration itself fails, recovery copies
are retained and their locations are attached to the error. Each replacement
is atomic, but the full batch is not a transaction for process crashes or
concurrent readers and writers.
Temporary-directory cleanup attempts every directory. Cleanup failures log
the leftover paths without failing an already published batch. If a write
or publication error is active, cleanup failures are attached as notes to
that original error.

Tracking stages also record the resolved source path, modification time,
and byte size in their Parquet metadata. Missing or changed provenance,
unreadable caches, and conflicting match IDs trigger restaging. Existing
tracking stages without provenance are rebuilt once, then reused on later
runs. Source checks use these file attributes rather than a content hash.
Tracking stages are written to temporary files beside their destination.
Their match identity is checked before atomic replacement, so failed writes
or replacements preserve the previous stage. Temporary files are removed
after success or handled failures.
Processed tracking outputs also use temporary writes and schema validation
before atomic replacement. With processed overwrite disabled, existing
outputs are reused; missing outputs are still created.
Integrated match files likewise use temporary writes and schema validation
before atomic replacement, preserving prior outputs after handled write or
replacement failures.

Possession processing first reconciles close ball estimates at the same
`(game_id, period, framenum)`. The primary planar tolerance is **1.0 m**:
all estimates must be finite, agree on height and other ball metadata, and
have known matching visibility. If the maximum pairwise x/y separation is
within the tolerance, each distinct pair receives equal weight in the mean.
Event rows remain separate. The integrated source files are preserved.
This is a research preprocessing choice, not a validated accuracy threshold.

Frame-level analysis output retains `period`, `ball_coordinates_reconciled`,
`ball_coordinate_spread_m`, and `ball_reconciliation_tolerance_m`. The spread
is recorded for compatible conflicting frames, including those exceeding
the tolerance; it is null for agreeing, incomplete, or incompatible frames.
Count unique physical keys rather than event/synthetic rows when reporting
reconciliation coverage.

Processed events retain the provider's `initialNonEvent` and `nonEvent`
flags as `initialnonevent` and `nonevent`. A true initial flag excludes
the identified player possession from tempo eligibility; a true action
flag excludes that action's annotated tracking frame. Disallowed
possessions also exclude their inclusive tracking start/end intervals.
Source tracking rows and possession IDs remain available for audit.
Integrated outputs resolve exclusion flags by parent and action IDs
independently, so a conflicting compound join key cannot conceal a known
disallowed action. The event metadata join still requires the exact key.
Every copy of an excluded frame is ineligible. Possession propagation,
synthetic pass endpoints, interpolation, and movement history reset at
these boundaries. Null flags remain unknown and do not trigger exclusion.

For sensitivity runs, pass `ball_reconciliation_tolerance_m=None` to
`pipelines.pipeline_possessions.run_pipeline` to disable reconciliation,
or supply another distance in metres. The same option is exposed by
`possessions_load` and `transform_possessions`. Use separate output
directories or names to retain each run. For example:

```python
from pipelines.pipeline_possessions import run_pipeline

run_pipeline(
    "data/integrated/gradient_sports",
    metadata_dir="data/raw/gradient_sports/metadata",
    output_dir="data/analysis/sensitivity/no_ball_reconciliation",
    ball_reconciliation_tolerance_m=None,
)
```

### 2. Reproduce the model dataframe

After the development pipeline finishes, create the final dataframe used to
fit the model:

```bash
bash scripts/reproduce_model_df.sh
```

This reads `data/analysis/modeldata_v0.parquet` and writes the curated model
dataframe to `data/analysis/model_data_vFINAL.parquet`.

Model curation retains player possessions with positive finite BST strictly
below **40 m/s** and excludes a whole player possession if any eligible
movement segment is **at or above 200 m/s**. Segment screening reads
`data/analysis/possessions.parquet`, using inferred possession ownership,
including synthetic pass endpoints. The frame data and model data must come
from a consistent pipeline run; missing movement coverage raises an error.
These are practical modeling restrictions, not validated physical limits.
Underlying tracking, possession metrics, and uncapped model data are retained
for audit. Retained BST values remain unchanged, and sequence covariates are
standardized after screening.

### 3. Fit the model

Open `src/tempoctrl/cmsac_model.ipynb` in Jupyter or VS Code and run the entire
notebook from top to bottom. The notebook reads the final model dataframe, fits
the Bayesian gamma model, and writes the fitted posterior to
`paper/results/tempo_gamma_posterior.nc`.

The notebook must finish successfully before the paper tables and figures can
be reproduced.

### 4. Reproduce the paper figures and tables

After the model notebook finishes, run:

```bash
bash scripts/reproduce_paper_figs_and_tables.sh
```

This regenerates the model-summary, fixed-effect, random-effect, and player-
archetype tables under `paper/tables/`. It also regenerates the possession,
tempo-distribution, player-effect, and player-archetype figures under
`paper/figures/`. Both PDF and PNG versions of those files are generated for 
downstream Quarto paper writing.

### OPTIONAL: Run the development pipeline for selected matches

To avoid running the whole set of matches, you can pass one or more numeric match IDs to
the selected-match development script:

```bash
# One match
bash scripts/dev_one_match_pipeline.sh 3859

# Multiple matches processed as one combined investigation subset
bash scripts/dev_one_match_pipeline.sh 3859 3860 3861
```

This option is useful for **only** for development and testing when running the complete
64-match workflow would require too much storage or processing time. Selected-
match outputs are written under `data/investigate/` and do not replace the
full-sample model inputs required to reproduce the paper results. 

For multiple selected matches, the script runs the event pipeline as one
batch before running tracking and integration for each match.

## Interactive possession viewer

Run the optional Streamlit application from the repository root:

```bash
uv run --extra viewer streamlit run apps/possession_viewer.py
```

See [the app guide](apps/README.md) for required data, playback controls,
and examples of using the package's renderer without Streamlit.

## Development and testing environments

## macOS

Specifications:

- MacBook Air M4 
- SSD: 512 GB
- RAM: 16 GB
- Apple Silicon Chip

### End-to-end reproduction time

The complete workflow was timed on the macOS development environment described
above using a clean clone, the full 64-match raw dataset, a new `uv`
environment, and a newly fitted model. No staged, processed, analysis, or
posterior files were carried into the run.

- `bash scripts/dev_full_pipeline.sh` took 31 minutes, 34 seconds.
- `bash scripts/reproduce_model_df.sh` took 9 seconds.
- Running `src/tempoctrl/cmsac_model.ipynb` from top to bottom took 12 minutes,
  57 seconds.
- `bash scripts/reproduce_paper_figs_and_tables.sh` took 17 seconds.

The complete four-stage workflow took approximately 44 minutes, 58 seconds.
Runtime will vary with hardware, operating system, and available processor
cores.

## Linux Mint xFCE

To be added soon...
