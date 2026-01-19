import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold, LeaveOneGroupOut

def evaluate_intra_subject(X, y, models):

    results = []
    # 5 splits, repeated 5 times 
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    
    print("[INFO] Starting Intra-Subject Benchmark...")
    
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X, y, cv=cv, n_jobs=1)
        mean_acc = np.mean(scores)
        std_acc = np.std(scores)
        
        results.append({'Model': name, 'Accuracy': mean_acc, 'Std': std_acc})
        print(f"{name}: {mean_acc:.2%} (+/- {std_acc:.2%})")
        
    return pd.DataFrame(results)

def evaluate_cross_subject(subjects_list, models, loader_func):
    
    print(f"[INFO] Starting Cross-Subject Benchmark on subjects: {subjects_list}")
    
    # Load and concatenate all data
    all_X, all_y, groups = [], [], []
    for sub in subjects_list:
        try:
            X, y = loader_func(sub)
            all_X.append(X)
            all_y.append(y)
            groups.extend([sub] * len(y))
        except Exception:
            print(f"[WARN] Skipping subject {sub}")
            continue
            
    X_total = np.concatenate(all_X)
    y_total = np.concatenate(all_y)
    groups = np.array(groups)

    X_total = X_total.astype(np.float64)

    # LOGO Validation
    logo = LeaveOneGroupOut()
    results = []
    
    for name, pipe in models.items():
        # Groups parameter ensures we test on a subject not seen during training
        scores = cross_val_score(pipe, X_total, y_total, groups=groups, cv=logo, n_jobs=1)
        mean_acc = np.mean(scores)
        
        results.append({'Model': name, 'Accuracy': mean_acc})
        print(f"{name}: {mean_acc:.2%} (Cross-Subject)")
        
    return pd.DataFrame(results)