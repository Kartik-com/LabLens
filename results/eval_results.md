# LabLens Evaluation Results

- **Backend:** `llamacpp_server`
- **Model:** `medgemma-2-E4B-it-UD-IQ3_XXS`
- **Temperature:** `0.0`
- **Samples evaluated:** 9
- **Total ground-truth tests:** 44

## Aggregate Metrics

| Metric | Score |
| --- | --- |
| Test Name Match Accuracy | 44/44 (100.0%) |
| Value Match Accuracy | 44/44 (100.0%) |
| Unit Match Accuracy | 44/44 (100.0%) |
| Flag Accuracy (Code vs Ground Truth) | 44/44 (100.0%) |
| JSON Failure Rate | 0/9 (0.0%) |
| Average Time per Report | 41.37s |

## Per-Report Breakdown

| Sample | Type | GT Tests | Extracted | Name Match | Value Match | Unit Match | Flag Match | JSON Failed | Retried | Time (s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| 01_cbc_clean.txt | TXT | 6 | 6 | 6/6 | 6/6 | 6/6 | 6/6 | No | No | 57.89 | OK |
| 02_lipid_panel.txt | TXT | 5 | 5 | 5/5 | 5/5 | 5/5 | 5/5 | No | No | 40.22 | OK |
| 03_liver_function.pdf | PDF | 6 | 6 | 6/6 | 6/6 | 6/6 | 6/6 | No | No | 47.60 | OK |
| 04_thyroid_panel.pdf | PDF | 4 | 4 | 4/4 | 4/4 | 4/4 | 4/4 | No | No | 32.28 | OK |
| 05_glucose_hba1c.txt | TXT | 5 | 5 | 5/5 | 5/5 | 5/5 | 5/5 | No | No | 39.52 | OK |
| 06_electrolytes_cmp.pdf | PDF | 6 | 6 | 6/6 | 6/6 | 6/6 | 6/6 | No | No | 47.38 | OK |
| 07_iron_vitamins.txt | TXT | 4 | 4 | 4/4 | 4/4 | 4/4 | 4/4 | No | No | 31.66 | OK |
| 08_messy_ocr_hard.txt | TXT | 4 | 4 | 4/4 | 4/4 | 4/4 | 4/4 | No | No | 35.72 | OK |
| 09_scanned_skewed_hard.pdf | PDF | 4 | 4 | 4/4 | 4/4 | 4/4 | 4/4 | No | No | 40.09 | OK |
