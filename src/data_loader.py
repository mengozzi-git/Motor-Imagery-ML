import mne
from mne.datasets import eegbci
import numpy as np

# Cut log
mne.set_log_level('WARNING')

def load_subject_data(subject_id):

    # Runs 4, 8, 12 correspond to Motor Imagery (fists) in dataset -- https://physionet.org/content/eegmmidb/1.0.0/
    runs = [4, 8, 12]
    
    print(f"[INFO] Loading data for Subject {subject_id}...")
    
    # Load and concatenate raw files of subject and only of runs selected
    try:
        raw_fnames = eegbci.load_data(subject_id, runs)
        raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in raw_fnames])
    except Exception as e:
        raise RuntimeError(f"Error loading subject {subject_id}: {e}")

    # Channel Standardization
    # Renames channels to standard 10-05 system
    eegbci.standardize(raw) 
    montage = mne.channels.make_standard_montage('standard_1005')
    raw.set_montage(montage)
    
    #  filter Mu (8-13 Hz) and Beta (15-30 Hz) bands -- cut drift and muscolar noise
    raw.filter(7., 30., fir_design='firwin', verbose=False)
    
    # Event Extraction
    # Map annotations: T1 = Left Hand (2), T2 = Right Hand (3) -- https://physionet.org/content/eegmmidb/1.0.0/
    events, _ = mne.events_from_annotations(raw, event_id={'T1': 2, 'T2': 3})
    
    # Epoching
    # Crop from 0.5s to 4.0s to avoid visual cue artifacts (0.5s to avoid initial visual cue)
    epochs = mne.Epochs(raw, events, 
                        event_id={'Left': 2, 'Right': 3}, 
                        tmin=0.5, 
                        tmax=4.0, 
                        baseline=None, 
                        preload=True, 
                        verbose=False)
    
    # Convert to float64 for numerical stability in CSP
    X = epochs.get_data(copy=True).astype(np.float64)
    y = epochs.events[:, -1]
    
    print(f"[INFO] Loaded shape: {X.shape}")
    return X, y