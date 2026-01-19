from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from mne.decoding import CSP


def get_models():
   
    models = {}

    # Classical Approach SOTA for BCI ( Common Spatial Patterns (Spatial Filtering) + Linear Discriminant Analysis (Classification))

    models['CSP + LDA'] = Pipeline([
        ('csp', CSP(n_components=4, reg='oas', log=True, norm_trace=False)),
        ('scaler', StandardScaler()), 
        ('lda', LDA())
    ])

    return models