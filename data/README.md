# Data

The raw data are not included in this repository. Download them from OpenNeuro:

**SeizeIT2**, dataset `ds005873`, version 1.1.0 (BIDS, CC0 license):
https://openneuro.org/datasets/ds005873

Only subject `sub-001`, session `ses-01` is needed. Files used:

- `sub-001/ses-01/mov/*_run-{03,05,07,08}_mov.edf`: movement data (accelerometer and gyroscope, 25 Hz)
- `sub-001/ses-01/eeg/*_run-{03,05,07,08}_events.tsv`: seizure annotations

One way to download only this subject, with the `openneuro-py` package:

```bash
pip install openneuro-py
openneuro-py download --dataset ds005873 --include sub-001/ses-01 --target-dir data/bids
```

Keep the BIDS folder layout. Then run the scripts with `data/bids` as the BIDS root.
