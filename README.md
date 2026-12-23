# Accelerometer Features for Seizure Analysis (SeizeIT2)

Frequency-domain analysis of wearable accelerometer (ACC) data during annotated epileptic
seizures, using the public SeizeIT2 dataset.

Course project for **Active Medical Devices (ELEC-H424)**, Master in Biomedical Engineering,
Université libre de Bruxelles (ULB).

- **Team:** Melika Shahbazi and Cauviya Kirubanandan
- **Supervisor:** Javier Sáez Acuña
- **Contributions:**
  - M. Shahbazi: frequency-domain analysis, multi-seizure specificity analysis, report writing
  - C. Kirubanandan: feature extraction code, statistical testing


## Question

Can movement features from a wearable accelerometer separate seizures from a patient's normal movement? We test this on all annotated seizures of one patient, with two ACC sensors (upper back and chest).

## Data

SeizeIT2 (OpenNeuro `ds005873`, v1.1.0, BIDS, CC0): multimodal recordings of people with
epilepsy, with seizure annotations by neurologists. This project uses subject `sub-001`,
session `ses-01`: four focal seizures (runs 03, 05, 07 and 08). Raw data are not included.
See [`data/README.md`](data/README.md) to download them.

## Method

1. Load the movement `.edf` files with MNE and the annotations from the BIDS `*_events.tsv` files.
2. Use only events labeled `sz_*` as seizures. Events labeled `impd` (impaired signal quality) are excluded.
3. Compute the Euclidean magnitude of the three ACC axes (25 Hz).
4. Split the signal into 4-second windows with 50% overlap.
5. For each window: FFT (mean removed, Hann window) and Welch PSD.
6. Features: band power in 0.5–2, 2–5, 5–10 and 10–12.5 Hz, the 5–10 Hz / total power
   ratio, spectral entropy (0.5–10 Hz), and axis-wise dominant frequency and spectral centroid.
7. Statistics:
   - **Single baseline:** the run-03 seizure against a same-length segment 30 min earlier
     (Wilcoxon rank-sum test and Cohen's d, also on non-overlapping windows).
   - **Specificity:** each seizure against 30 random background segments of the same length,
     at least 30 min from any annotated event. The result is the seizure's percentile.

## Main results

- **Run-03 seizure vs. single baseline** (focal impaired awareness, non-motor, during sleep):
  low-band power rose by about 70,200% and spectral entropy fell by 9.7%. All tested features
  differed significantly (p < 10⁻³).
- **Against 30 background segments,** the effect mostly disappears. Movement energy placed
  three of four seizures at or above the 77th percentile, but only the run-03 seizure exceeded
  nearly all background segments. Spectral entropy was typical for every seizure. The tonic
  seizure (run-07) could not be told apart from background.
- **Conclusion:** for this patient, accelerometry alone captures focal seizures only weakly,
  and a single-baseline comparison overstates how well ACC features separate seizures.

Full report: [ResearchGate](https://www.researchgate.net/publication/419744392_Feature_Extraction_from_Wearable_Biosignals_for_Seizure_Analysis).
Numbers: [`results/`](results/).

## Repository structure

```
src/acc_features.py          feature functions (magnitude, windows, FFT, Welch, band power, entropy)
analysis/primary_seizure.py  run-03 seizure vs. single baseline -> figures 3-7, 9, 10 and results/primary_*
analysis/all_seizures.py     all seizures, both sensors, vs. 30 background segments -> figure 11
results/                     output tables (CSV, JSON)
data/                        download instructions (no raw data)
```

## How to run

```bash
pip install -r requirements.txt
python analysis/primary_seizure.py data/bids
python analysis/all_seizures.py data/bids
```

Run from the repository root. `data/bids` is the folder that contains `sub-001/`.

## Data license

SeizeIT2 is released under CC0 on OpenNeuro.

## Reference

Bhagubai, M., et al. (2025). SeizeIT2: Wearable dataset of patients with focal epilepsy.
*Scientific Data*, 12, 1228. https://doi.org/10.1038/s41597-025-05580-x
