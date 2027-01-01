# Dataset Sources and Access Conditions

No raw ECG waveforms or third-party dataset files are redistributed in this repository or its accompanying Figshare release. Researchers wishing to re-run preprocessing, training, or evaluation from scratch must obtain the original datasets directly from their official repositories under the applicable licenses and access conditions below.

| Dataset | Official Source / URL | Role in Study (R1 & R2) | Grouping Unit in R2 Bootstrap | Verified License & Access Conditions |
|---|---|---|---|---|
| **MIT-BIH Arrhythmia Database (`mitdb`)** | PhysioNet: https://physionet.org/content/mitdb/ (Moody & Mark, 2001) | Source database: 44 non-paced records; 4 AAMI classes (`N`, `S`, `V`, `F`). Records `201` and `202` belong to the same subject across DS-1 and DS-2. **R2 strict protocols (`R2-E1`, `R2-E3`) exclude both `201` and `202` everywhere** (training, validation, scaling, early stopping, evaluation). | **Patient** (`201` and `202` merged into one cluster `mitdb_p201_202`; all other records are distinct clusters) | **ODC-By v1.0** — Open Access; free to share, modify, and use with attribution. |
| **St Petersburg INCART 12-lead Arrhythmia Database (`incartdb`)** | PhysioNet: https://physionet.org/content/incartdb/ | External beat-annotated database (75 records from 32 patients; Lead II; capped at 1,500 beats/record). Official patient mapping: https://physionet.org/content/incartdb/1.0.0/files-patients-diagnoses.txt. **R2 corrected aggregation (`R2-E2`) uses a patient-disjoint 39 train / 6 val / 30 test record partition (16 / 3 / 13 patients; zero overlap)**, superseding R1's record-level 37/3/35 split. | **Patient** (WFDB header `# patient N`, cross-checked with official PhysioNet table; 75/75 header-confirmed) | **ODC-By v1.0** — Open Access; free to share, modify, and use with attribution. |
| **MIT-BIH Supraventricular Arrhythmia Database (`svdb`)** | PhysioNet: https://physionet.org/content/svdb/ (Greenwald et al., 1990) | External beat-annotated database (78 records; first channel; capped at 1,500 beats/record). Used for cross-database shift detection, classification, and matched-beat R-peak evaluation. | **Record** (`grouping_unit = record`; SVDB publishes no patient identifiers) | **ODC-By v1.0** — Open Access; free to share, modify, and use with attribution. |
| **PTB-XL ECG Dataset (`ptb-xl`)** | PhysioNet: https://physionet.org/content/ptb-xl/ (Wagner et al., 2020) | External database without beat-level annotations (2,000 attempted / 1,994 usable records in R2-E8 detector shift evaluation). Record-level labels are never broadcast to single beats. | **Record** (`grouping_unit = record`; `ptbxl_database.csv` was not present in the executed R2 packaging) | **CC BY 4.0** — Open Access; attribution required. |
| **Kaggle ECG Heartbeat Categorization Dataset (`shayanfazeli/heartbeat`)** | Kaggle: https://www.kaggle.com/datasets/shayanfazeli/heartbeat (Kachuee et al., 2018) | Pre-segmented 187-sample MIT-BIH beats (87,554 train + 21,892 test; 5 AAMI classes `N`, `S`, `V`, `F`, `Q`) used only in the historical R1 same-patient split protocol. Contains no patient/record identifiers. | Not applicable (historical R1 only; no record/patient IDs) | **Unknown** on Kaggle dataset card; derived from PhysioNet MIT-BIH (`ODC-By v1.0`) and PTB Diagnostic ECG Database. Cite Kachuee et al. (2018) and comply with underlying PhysioNet terms. |

## Download Instructions

### PhysioNet WFDB Databases (`mitdb`, `incartdb`, `svdb`, `ptb-xl`)
```bash
# Example using wget (respect PhysioNet rate limits):
wget -r -N -c -np https://physionet.org/files/mitdb/1.0.0/
wget -r -N -c -np https://physionet.org/files/incartdb/1.0.0/
wget -r -N -c -np https://physionet.org/files/svdb/1.0.0/
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
```
Arrange them under `<ECG_DATA_ROOT>/physionet/{mitdb,incart,svdb}` and `<ECG_DATA_ROOT>/ptbxl/WFDB` (or set `ECG_DATA_ROOT` to your local directory; discovery searches up to 6 levels deep).

### Kaggle MIT-BIH Pre-Segmented Mirror (Historical R1 Only)
Download `mitbih_train.csv` and `mitbih_test.csv` from `https://www.kaggle.com/datasets/shayanfazeli/heartbeat` (requires a free Kaggle account or `kaggle datasets download -d shayanfazeli/heartbeat`) and place them under `<ECG_DATA_ROOT>/heartbeat/`.

## Redistribution & Ethics Statement

Public dataset record identifiers (e.g., `mitdb/100`, `incartdb/I01`, `svdb/800`) are retained solely where permitted by upstream licenses and scientifically necessary for reproducibility of splits, matching audits, and cluster-bootstrap evaluations. No raw ECG waveforms, patient-identifiable data, or model checkpoints are redistributed in this release.
