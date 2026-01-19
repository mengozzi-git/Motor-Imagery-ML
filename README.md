# Motor Imagery EEG Classification

This project implements a Brain-Computer Interface (BCI) system for Motor Imagery classification using electroencephalography (EEG) signals. Motor Imagery refers to the mental simulation of movement without actual execution, which produces detectable patterns in the sensorimotor cortex. The system processes EEG data from the PhysioNet EEGBCI dataset, applying bandpass filtering to isolate the Mu (8-13 Hz) and Beta (15-30 Hz) rhythms associated with motor planning. Feature extraction is performed using Common Spatial Patterns (CSP), a spatial filtering technique that maximizes the variance difference between classes. Classification is achieved through Linear Discriminant Analysis (LDA). The pipeline achieves approximately 70% accuracy for intra-subject classification and 50% for cross-subject generalization, consistent with state-of-the-art results for traditional machine learning approaches in Motor Imagery BCI.

## Features

- Automatic data download via `mne.datasets.eegbci`
- Complete preprocessing pipeline: standard 10-05 montage, bandpass filtering (7-30 Hz)
- Optimized epoching: 0.5-4.0s window to avoid visual cue artifacts
- State-of-the-art BCI approach: CSP + LDA pipeline
- Dual benchmark modes: Intra-subject and Cross-subject evaluation

## Project Structure

```
motor_imagery_ML/
├── src/
│   ├── __init__.py          # Package initialization
│   ├── data_loader.py       # EEG data loading & preprocessing
│   ├── models.py            # ML pipeline definitions
│   └── evaluation.py        # Benchmark functions
├── Notebook/
│   └── main_demo.ipynb      # Main demonstration notebook
├── README.md
└── requirements.txt
```


## Results

| Evaluation Mode | Model | Accuracy |
|-----------------|-------|----------|
| Intra-Subject | CSP + LDA | ~70% ± 15% |
| Cross-Subject | CSP + LDA | ~50% |


## Methodology

### Pipeline Architecture

Raw EEG → Bandpass (7-30 Hz) → Epoching (0.5-4.0s) → CSP → StandardScaler → LDA → Prediction


### Key Components

| Component | Description |
|-----------|-------------|
| CSP | Common Spatial Patterns - extracts discriminative spatial filters |
| LDA | Linear Discriminant Analysis - linear classifier |
| RSKF | RepeatedStratifiedKFold - robust intra-subject validation |
| LOGO | LeaveOneGroupOut - realistic cross-subject validation |

## Dataset

This project uses the EEGBCI Motor Movement/Imagery Dataset from PhysioNet.

- 109 subjects × 64 EEG channels
- Sampling rate: 160 Hz
- Tasks used: Runs 4, 8, 12 (Motor Imagery: left/right fist)
- Classes: Left Hand (T1) vs Right Hand (T2)

[PhysioNet EEGBCI Dataset](https://physionet.org/content/eegmmidb/1.0.0/)

## References

1. McFarland DJ, Miner LA, Vaughan TM, Wolpaw JR. Mu and beta rhythm topographies during motor imagery and actual movements. Brain Topogr. 2000 Spring;12(3):177-86. doi: 10.1023/a:1023437823106. PMID: 10791681.
2. Pfurtscheller G, Lopes da Silva FH. Event-related EEG/MEG synchronization and desynchronization: basic principles. Clin Neurophysiol. 1999 Nov;110(11):1842-57. doi: 10.1016/s1388-2457(99)00141-8. PMID: 10576479.
3. Pfurtscheller G, Neuper C. Motor imagery activates primary sensorimotor area in humans. Neurosci Lett. 1997 Dec 19;239(2-3):65-8. doi: 10.1016/s0304-3940(97)00889-6. PMID: 9469657.
