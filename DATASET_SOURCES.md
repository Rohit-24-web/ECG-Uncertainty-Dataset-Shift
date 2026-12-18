# Dataset Sources and Access Conditions

No raw ECG waveforms or third-party dataset files are redistributed in the accompanying Figshare release. Researchers wishing to re-run preprocessing, training, or evaluation from scratch must obtain the original datasets directly from their official repositories under the applicable licenses and access conditions below.

| Dataset | Official Source / URL | Role in Study | Verified License & Access Conditions |
|---|---|---|---|
| **MIT-BIH Arrhythmia Database (`mitdb`)** | PhysioNet: https://physionet.org/content/mitdb/ (Moody & Mark, 2001) | Source database: DS-1/DS-2 De Chazal record split (44 non-paced records; 4 AAMI classes N, S, V, F; records 201 and 202 share a patient across DS-1 and DS-2), DS-1 5-fold CV, swapped DS-2→DS-1, and same-patients preprocessing control. | **Open Data Commons Attribution License v1.0 (ODC-By v1.0)** — Open Access; free to share, modify, and use with attribution. |
| **St Petersburg INCART 12-lead Arrhythmia Database (`incartdb`)** | PhysioNet: https://physionet.org/content/incartdb/ | External beat-annotated database (75 records from 32 patients; capped at 1,500 beats/record; Lead II). Used for cross-database shift detection, classification, error detection, and DS-1+INCART dataset aggregation (37 train / 3 val / 35 held-out records). | **Open Data Commons Attribution License v1.0 (ODC-By v1.0)** — Open Access; free to share, modify, and use with attribution. |
| **MIT-BIH Supraventricular Arrhythmia Database (`svdb`)** | PhysioNet: https://physionet.org/content/svdb/ (Greenwald et al., 1990) | External beat-annotated database (78 records; capped at 1,500 beats/record; first channel). Used for cross-database shift detection, classification, and error detection. | **Open Data Commons Attribution License v1.0 (ODC-By v1.0)** — Open Access; free to share, modify, and use with attribution. |
| **PTB-XL ECG Dataset (`ptb-xl`)** | PhysioNet: https://physionet.org/content/ptb-xl/ (Wagner et al., 2020) | External database without beat-level annotations (1,859 records / 9,295 Lead II beats for shift detection; separate 931 normal-sinus-rhythm records / 4,655 beats for the normal-beats-only contrast). Record-level labels are never broadcast to single beats. | **Creative Commons Attribution 4.0 International (CC BY 4.0)** — Open Access; attribution required. |
| **Kaggle ECG Heartbeat Categorization Dataset (`shayanfazeli/heartbeat`)** | Kaggle: https://www.kaggle.com/datasets/shayanfazeli/heartbeat (Kachuee et al., 2018) | Pre-segmented 187-sample MIT-BIH beats (87,554 train + 21,892 test beats; 5 AAMI classes N, S, V, F, Q) used for the same-patient split protocol. Contains no patient/record identifiers. | **Unknown** on Kaggle dataset card; derived from PhysioNet MIT-BIH (`ODC-By v1.0`) and PTB Diagnostic ECG Database. Cite Kachuee et al. (2018) and comply with underlying PhysioNet terms. |

## Download Instructions

### PhysioNet WFDB Databases (`mitdb`, `incartdb`, `svdb`, `ptb-xl`)
PhysioNet open-access databases can be downloaded using `wget` or the `wfdb` Python package:
```bash
# Example using wget (follow PhysioNet rate limits):
wget -r -N -c -np https://physionet.org/files/mitdb/1.0.0/
wget -r -N -c -np https://physionet.org/files/incartdb/1.0.0/
wget -r -N -c -np https://physionet.org/files/svdb/1.0.0/
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
```
Refer to `src/data/discovery.py` in `ecg_source_code.zip` for the directory layout expected by the training and evaluation scripts.

### Kaggle MIT-BIH Pre-Segmented Mirror
Download `mitbih_train.csv` and `mitbih_test.csv` from `https://www.kaggle.com/datasets/shayanfazeli/heartbeat` (requires a free Kaggle account or `kaggle datasets download -d shayanfazeli/heartbeat`) and place them under `<DATA_ROOT>/heartbeat/`.
