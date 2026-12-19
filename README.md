<h1 align="center">Estimating abdominal aortic aneurysm wall instability using domain-generalizable hierarchical windowed attention</h1>

<p align="center"><strong>DG-HWA</strong> &nbsp; · &nbsp; Triphasic CT angiography &nbsp; · &nbsp; 12-month follow-up</p>

DG-HWA estimates the risk of abdominal aortic aneurysm wall instability from a patient's first eligible CT angiography (CTA) examination. The study follows adults with an infrarenal aneurysm at least 30 mm in diameter. Its composite outcome includes rupture, a new sign of instability on CTA, or rapid aneurysm expansion.

### One examination, three phases

The model receives aligned non-contrast, arterial and 70-second delayed images. A sac mask centres a **96 × 96 × 64** voxel crop at **0.8 × 0.8 × 1.0 mm** spacing. A convolution embeds each 4 × 4 × 2 patch. Shifted attention windows connect neighbouring patches, and each merge halves the grid along all three axes.

| Encoder | First stage | Second stage | Third stage | Fourth stage |
|:--|:--:|:--:|:--:|:--:|
| Token grid | 24 × 24 × 32 | 12 × 12 × 16 | 6 × 6 × 8 | 3 × 3 × 4 |
| Channels | 48 | 96 | 192 | 384 |
| Blocks | 2 | 2 | 6 | 2 |
| Attention heads | 3 | 6 | 6 | 12 |

Attention pooling combines the final 36 tokens into one patient score. During training, the model varies local feature statistics and compares attention maps across two views of the same examination.

### How the study separates patients

**Development at Site A** &nbsp; The manuscript reports 1,742 patients and 198 events from 2016 through 2023. Five patient-level folds preserve the event distribution. Pooled out-of-fold scores set a threshold targeting 90% sensitivity.

**External assessment at Site B** &nbsp; The study applies the fixed threshold to 1,106 patients from the same period, including 139 with an event. The analysis compares DG-HWA with aneurysm diameter and a clinical model.

**Prospective follow-up at both sites** &nbsp; From March 2024 through May 2025, the study recorded 1,501 examinations in 1,348 patients. Of these patients, 1,054 received scores and 112 of those had an event. Coverage uses all 1,348 patients as its denominator.

### Working with study records

Access to the source cohort requires a consortium data-use agreement. The repository contains the [published aggregate counts](code/protocol/reported_cohorts.json) only. Keep de-identified records and derived files in approved storage.

Use Python 3.12 from the `code` directory. The [training protocol](code/protocol/main.yaml) uses a CUDA device, AdamW, batches of eight and an 80-epoch cosine schedule.

```sh
python -m pip install -r requirements.txt
python -m wall_attention schema fields.json
```

Place `exams.csv`, `outcomes.csv` and `images.csv` in `records` using the [field and image conventions](evidence/records.txt). The image table links each examination to its NIfTI volumes or NPZ archive. Use a new `prepared` directory for each export.

```sh
python -m wall_attention cohorts records prepared --images
python -m wall_attention study --root runs \
  --development prepared/development/index.csv \
  --external prepared/external/index.csv \
  --prospective prepared/prospective/index.csv
python -m wall_attention tables runs derived
```

The cohort report in `prepared/audit.json` compares observed counts with the manuscript. The tables in `derived` summarise discrimination, calibration, operating characteristics, subgroup estimates and decision curves. The [method notes](evidence/decisions.txt) explain the engineering choices behind these analyses.
