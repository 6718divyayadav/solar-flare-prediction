#Task 1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
df = pd.read_csv(r"C:\Users\dell\Downloads\training_data_M5_24.csv")
feature_cols = ['USFLUX', 'TOTUSJH', 'TOTUSJZ', 'MEANALP', 'R_VALUE',
                 'TOTPOT', 'SAVNCPP', 'AREA_ACR', 'ABSNJZH']

print(df.head())
print(f'Rows:    {df.shape[0]:,}')
print(f'Columns: {df.shape[1]}')
print()
print('Column names:', list(df.columns))
print(df.dtypes)
print()
print('Unique NOAA_AR:', df['NOAA_AR'].nunique())
print('Unique HARPNUM:', df['HARPNUM'].nunique())
print('Active regions (NOAA_AR) mapped to >1 HARPNUM:', (df.groupby('NOAA_AR')['HARPNUM'].nunique() > 1).sum())
print('HARPNUM values mapped to >1 NOAA_AR:', (df.groupby('HARPNUM')['NOAA_AR'].nunique() > 1).sum())
try:
    pd.to_datetime(df['DATE__OBS'])
    print('Parsed cleanly.')
except ValueError as e:
    print('Naive parsing failed:', e)

uses_iso_format = df['DATE__OBS'].str.contains('T')
print()
print('Rows using "YYYY-MM-DD HH:MM:SS" format:', (~uses_iso_format).sum())
print('Rows using ISO "...T...Z" format:       ', uses_iso_format.sum())
missing = df.isnull().sum()
print(missing)
print()
print('Total missing cells:', missing.sum())
print('Fully duplicated rows:                                  ', df.duplicated().sum())
print('Rows with duplicate feature values (9 features only):   ', df.duplicated(subset=feature_cols).sum())
print('Rows with duplicate (DATE__OBS, HARPNUM) pairs:          ', df.duplicated(subset=['DATE__OBS', 'HARPNUM']).sum())
counts = df['Flare'].value_counts()
pct = df['Flare'].value_counts(normalize=True).mul(100).round(2)
print(pd.DataFrame({'count': counts, 'pct': pct.astype(str) + '%'}))
pad = df[df['Flare'] == 'padding']
print('Unique combinations of the 9 features within padding rows:', pad[feature_cols].drop_duplicates().shape[0])
print()
print('That single combination is:')
print(pad[feature_cols].drop_duplicates().to_string(index=False))
print()
print('padding rows are exactly the ISO-timestamp rows:', (uses_iso_format == (df['Flare'] == 'padding')).all())

clean = df[df['Flare'] != 'padding'].copy()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))

df['Flare'].value_counts().reindex(['N', 'padding', 'P']).plot(
    kind='bar', ax=ax[0], color=['#4C72B0', '#999999', '#C44E52'])
ax[0].set_title('All raw Flare values (incl. padding)')
ax[0].set_ylabel('Row count')
ax[0].tick_params(axis='x', rotation=0)

clean['Flare'].value_counts().reindex(['N', 'P']).plot(
    kind='bar', ax=ax[1], color=['#4C72B0', '#C44E52'])
ax[1].set_title('Flare classes after dropping padding (11:1 imbalance)')
ax[1].set_ylabel('Row count')
ax[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.show()
print(clean[feature_cols].describe().T)
print()
print('Skewness:')
print(clean[feature_cols].skew().round(2))

fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, col in zip(axes.flatten(), feature_cols):
    ax.hist(clean[col], bins=50, color='#4C72B0', edgecolor='none')
    ax.set_title(col)
fig.suptitle('Feature Distributions (padding excluded)', y=1.02, fontsize=14)
plt.tight_layout()
plt.show()
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, col in zip(axes.flatten(), feature_cols):
    sns.boxplot(data=clean, x='Flare', y=col, ax=ax, order=['N', 'P'],
                hue='Flare', palette={'N': '#4C72B0', 'P': '#C44E52'},
                legend=False, showfliers=False)
    ax.set_title(col)
    ax.set_xlabel('')
fig.suptitle('Feature Distribution by Flare Class (outliers hidden for scale)', y=1.02, fontsize=14)
plt.tight_layout()
plt.show()

target = (clean['Flare'] == 'P').astype(int)

summary = pd.DataFrame({
    'mean_N': clean.loc[clean.Flare == 'N', feature_cols].mean(),
    'mean_P': clean.loc[clean.Flare == 'P', feature_cols].mean(),
})
summary['abs_mean_diff'] = (summary['mean_P'] - summary['mean_N']).abs()
summary['corr_with_target'] = [clean[c].corr(target) for c in feature_cols]
summary = summary.sort_values('abs_mean_diff', ascending=False)
print(summary.round(3))
plt.figure(figsize=(8, 6))
sns.heatmap(clean[feature_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, cbar_kws={'shrink': 0.8})
plt.title('Feature Correlation Matrix (padding excluded)')
plt.tight_layout()
plt.show()



#Task 2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
df = pd.read_csv(r"C:\Users\dell\Downloads\training_data_M5_24.csv")
clean = df[df['Flare'] != 'padding'].copy()   

feature_cols = ['USFLUX', 'TOTUSJH', 'TOTUSJZ', 'MEANALP', 'R_VALUE',
                 'TOTPOT', 'SAVNCPP', 'AREA_ACR', 'ABSNJZH']
X = clean[feature_cols].values
y = (clean['Flare'] == 'P').astype(int).values   
groups = clean['HARPNUM'].values                  

print('Positive rate:', round(y.mean(), 4))
print('A model that always predicts "no flare" would score accuracy =', round(1 - y.mean(), 4))

N_SPLITS = 3
N_ESTIMATORS = 100
RANDOM_STATE = 42

def run_cv(resample_fn=None, class_weight=None):
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows, cm_total = [], np.zeros((2, 2), dtype=int)
    for tr_idx, va_idx in sgkf.split(X, y, groups):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        if resample_fn is not None:
            X_tr, y_tr = resample_fn(X_tr, y_tr, RANDOM_STATE)
        model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE,
                                        class_weight=class_weight, n_jobs=-1)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_va)
        prob = model.predict_proba(X_va)[:, 1]
        rows.append(dict(accuracy=accuracy_score(y_va, pred),
                          precision=precision_score(y_va, pred, zero_division=0),
                          recall=recall_score(y_va, pred, zero_division=0),
                          f1=f1_score(y_va, pred, zero_division=0),
                          roc_auc=roc_auc_score(y_va, prob)))
        cm_total += confusion_matrix(y_va, pred, labels=[0, 1])
    return pd.DataFrame(rows).mean(), cm_total
baseline_metrics, baseline_cm = run_cv(resample_fn=None, class_weight=None)
print(baseline_metrics.round(4))
print(baseline_cm)
weighted_metrics, weighted_cm = run_cv(resample_fn=None, class_weight='balanced')
print(weighted_metrics.round(4))
print(weighted_cm)
def undersample(X_train, y_train, rs):
    rng = np.random.RandomState(rs)
    idx_pos = np.where(y_train == 1)[0]
    idx_neg = np.where(y_train == 0)[0]
    idx_neg_s = rng.choice(idx_neg, size=len(idx_pos), replace=False)
    idx = np.concatenate([idx_pos, idx_neg_s])
    rng.shuffle(idx)
    return X_train[idx], y_train[idx]

under_metrics, under_cm = run_cv(resample_fn=undersample, class_weight=None)
print(under_metrics.round(4))
print(under_cm)
def oversample(X_train, y_train, rs):
    rng = np.random.RandomState(rs)
    idx_pos = np.where(y_train == 1)[0]
    idx_neg = np.where(y_train == 0)[0]
    idx_pos_s = rng.choice(idx_pos, size=len(idx_neg), replace=True)
    idx = np.concatenate([idx_neg, idx_pos_s])
    rng.shuffle(idx)
    return X_train[idx], y_train[idx]

over_metrics, over_cm = run_cv(resample_fn=oversample, class_weight=None)
print(over_metrics.round(4))
print(over_cm)
summary = pd.DataFrame({
    'baseline': baseline_metrics,
    'class_weight=balanced': weighted_metrics,
    'random undersampling': under_metrics,
    'random oversampling': over_metrics,
}).T[['accuracy', 'precision', 'recall', 'f1', 'roc_auc']]
print(summary.round(4))






#Task 3
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.inspection import permutation_importance
df = pd.read_csv(r"C:\Users\dell\Downloads\training_data_M5_24.csv")
clean = df[df['Flare'] != 'padding'].copy()
feature_cols = [
    'USFLUX', 'TOTUSJH', 'TOTUSJZ', 'MEANALP',
    'R_VALUE', 'TOTPOT', 'SAVNCPP',
    'AREA_ACR', 'ABSNJZH'
]

SHIFT = 2
clean['free_energy_density'] = clean['TOTPOT'] / (clean['AREA_ACR'] + SHIFT)
clean['shear_per_flux'] = clean['TOTUSJH'] / (clean['USFLUX'] + SHIFT)
clean['net_current_density'] = clean['SAVNCPP'] / (clean['AREA_ACR'] + SHIFT)
clean['pil_free_energy'] = clean['R_VALUE'] * clean['TOTPOT']
clean['twist_energy_interaction'] = clean['MEANALP'] * clean['TOTPOT']
clean['helicity_organization'] = clean['ABSNJZH'] / (clean['TOTUSJH'] + SHIFT)

new_feature_cols = [
    'free_energy_density',
    'shear_per_flux',
    'net_current_density',
    'pil_free_energy',
    'twist_energy_interaction',
    'helicity_organization'
]

all_feature_cols = feature_cols + new_feature_cols
target = (clean['Flare'] == 'P').astype(int)
print("Correlation with target:")
for c in new_feature_cols:
    print(f"{c:26s} : {clean[c].corr(target):.4f}")

print()
print("Maximum correlation with original features:")
for c in new_feature_cols:
    corrs = clean[feature_cols].corrwith(clean[c]).abs().sort_values(ascending=False)
    print(f"{c:26s} --> {corrs.index[0]} : {corrs.iloc[0]:.4f}")
y = target.values
groups = clean['HARPNUM'].values

N_SPLITS = 3
N_ESTIMATORS = 50
RANDOM_STATE = 42
def run_cv(cols):

    X = clean[cols].values

    sgkf = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    rows = []

    for tr_idx, va_idx in sgkf.split(X, y, groups):

        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=1
        )

        model.fit(X[tr_idx], y[tr_idx])

        pred = model.predict(X[va_idx])
        prob = model.predict_proba(X[va_idx])[:, 1]

        rows.append({
            'accuracy': accuracy_score(y[va_idx], pred),
            'precision': precision_score(y[va_idx], pred, zero_division=0),
            'recall': recall_score(y[va_idx], pred, zero_division=0),
            'f1': f1_score(y[va_idx], pred, zero_division=0),
            'roc_auc': roc_auc_score(y[va_idx], prob)
        })

    return pd.DataFrame(rows).mean()
print("\nPerformance using original 9 features:")
print(run_cv(feature_cols).round(4))

print("\nPerformance using all 15 features:")
print(run_cv(all_feature_cols).round(4))

sgkf = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

X = clean[all_feature_cols].values

importances = []

for tr_idx, va_idx in sgkf.split(X, y, groups):

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    model.fit(X[tr_idx], y[tr_idx])

    pi = permutation_importance(
        model,
        X[va_idx],
        y[va_idx],
        scoring='average_precision',
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    importances.append(pi.importances_mean)
imp = pd.Series(
    np.mean(importances, axis=0),
    index=all_feature_cols
).sort_values(ascending=False)

print("\nPermutation Importance (New Features Only):")
print(imp[new_feature_cols].round(4))







#Task 4
import numpy as np
import pandas as pd

SHIFT = 2
feature_cols = ['USFLUX', 'TOTUSJH', 'TOTUSJZ', 'MEANALP', 'R_VALUE',
                 'TOTPOT', 'SAVNCPP', 'AREA_ACR', 'ABSNJZH']

def prep(path):
    d = pd.read_csv(path)
    d = d[d['Flare'] != 'padding'].copy()
    d['net_current_density'] = d['SAVNCPP'] / (d['AREA_ACR'] + SHIFT)
    d['helicity_organization'] = d['ABSNJZH'] / (d['TOTUSJH'] + SHIFT)
    return d

final_feature_cols = feature_cols + ['net_current_density', 'helicity_organization']
train = prep(r"C:\Users\dell\Downloads\training_data_M5_24.csv")
test = prep(r"C:\Users\dell\Downloads\testing_data_M5_24.csv")

X_train_full = train[final_feature_cols].values
y_train_full = (train['Flare'] == 'P').astype(int).values
groups_full = train['HARPNUM'].values

X_test = test[final_feature_cols].values
y_test = (test['Flare'] == 'P').astype(int).values

print('Train:', X_train_full.shape, 'positive rate:', round(y_train_full.mean(), 4))
print('Test: ', X_test.shape, 'positive rate:', round(y_test.mean(), 4))

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, roc_curve)
import time

RANDOM_STATE = 42

def undersample(X_tr, y_tr, rs):
    rng = np.random.RandomState(rs)
    idx_pos = np.where(y_tr == 1)[0]
    idx_neg = np.where(y_tr == 0)[0]
    idx_neg_s = rng.choice(idx_neg, size=len(idx_pos), replace=False)
    idx = np.concatenate([idx_pos, idx_neg_s])
    rng.shuffle(idx)
    return X_tr[idx], y_tr[idx]

def tune(name, build_fn, param_grid, n_splits=3):
    print(f'--- tuning {name} ---')
    best_f1, best_params = -1, None
    for params in param_grid:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        f1s = []
        for tr_idx, va_idx in sgkf.split(X_train_full, y_train_full, groups_full):
            X_tr, y_tr = undersample(X_train_full[tr_idx], y_train_full[tr_idx], RANDOM_STATE)
            model = build_fn(**params)
            model.fit(X_tr, y_tr)
            pred = model.predict(X_train_full[va_idx])
            f1s.append(f1_score(y_train_full[va_idx], pred, zero_division=0))
        mean_f1 = np.mean(f1s)
        print(f'    {params} -> CV F1={mean_f1:.4f}')
        if mean_f1 > best_f1:
            best_f1, best_params = mean_f1, params
    print(f'  BEST: {best_params} (CV F1={best_f1:.4f})')
    return best_params

dt_grid = [
    {'max_depth': 8,  'min_samples_leaf': 20, 'random_state': RANDOM_STATE},
    {'max_depth': 15, 'min_samples_leaf': 5,  'random_state': RANDOM_STATE},
    {'max_depth': None, 'min_samples_leaf': 1, 'random_state': RANDOM_STATE},
]
rf_grid = [
    {'n_estimators': 200, 'max_depth': 10,   'random_state': RANDOM_STATE, 'n_jobs': -1},
    {'n_estimators': 300, 'max_depth': None, 'random_state': RANDOM_STATE, 'n_jobs': -1},
]
ada_grid = [
    {'estimator': DecisionTreeClassifier(max_depth=1), 'n_estimators': 100, 'learning_rate': 1.0, 'random_state': RANDOM_STATE},
    {'estimator': DecisionTreeClassifier(max_depth=2), 'n_estimators': 200, 'learning_rate': 0.5, 'random_state': RANDOM_STATE},
]
gb_grid = [
    {'n_estimators': 100, 'learning_rate': 0.1,  'max_depth': 3, 'random_state': RANDOM_STATE},
    {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 3, 'random_state': RANDOM_STATE},
]

best_dt  = tune('Decision Tree',     lambda **p: DecisionTreeClassifier(**p), dt_grid)
best_rf  = tune('Random Forest',     lambda **p: RandomForestClassifier(**p), rf_grid)
best_ada = tune('AdaBoost',          lambda **p: AdaBoostClassifier(**p), ada_grid)
best_gb  = tune('Gradient Boosting', lambda **p: GradientBoostingClassifier(**p), gb_grid)

import xgboost as xgb  
rng = np.random.RandomState(RANDOM_STATE)
idx_pos = np.where(y_train_full == 1)[0]
idx_neg = np.where(y_train_full == 0)[0]
idx_neg_s = rng.choice(idx_neg, size=len(idx_pos), replace=False)
idx = np.concatenate([idx_pos, idx_neg_s])
rng.shuffle(idx)
X_train_bal, y_train_bal = X_train_full[idx], y_train_full[idx]

models = {
    'Decision Tree': DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1),
    'AdaBoost': AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=200,
                                    learning_rate=0.5, random_state=RANDOM_STATE),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                                      random_state=RANDOM_STATE),
    'XGBoost': xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                  subsample=0.8, colsample_bytree=0.8,
                                  random_state=RANDOM_STATE, eval_metric='logloss'),
}
for model in models.values():
    model.fit(X_train_bal, y_train_bal)

results, roc_data = [], {}
for name, model in models.items():
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    roc_data[name] = roc_curve(y_test, prob)[:2]
    results.append(dict(model=name,
                         accuracy=accuracy_score(y_test, pred),
                         precision=precision_score(y_test, pred, zero_division=0),
                         recall=recall_score(y_test, pred, zero_division=0),
                         f1=f1_score(y_test, pred, zero_division=0),
                         roc_auc=roc_auc_score(y_test, prob)))

summary = pd.DataFrame(results).set_index('model')
print(summary.round(4))

import matplotlib.pyplot as plt

plt.figure(figsize=(7, 6))
for name, (fpr, tpr) in roc_data.items():
    plt.plot(fpr, tpr, label=f'{name} (AUC={summary.loc[name, "roc_auc"]:.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves on Held-Out Test Set')
plt.legend()
plt.tight_layout()
plt.show()



#Task 5
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

SHIFT = 2

feature_cols = [
    'USFLUX', 'TOTUSJH', 'TOTUSJZ', 'MEANALP',
    'R_VALUE', 'TOTPOT', 'SAVNCPP',
    'AREA_ACR', 'ABSNJZH'
]

def prep(path):
    d = pd.read_csv(path)
    d = d[d['Flare'] != 'padding'].copy()

    d['net_current_density'] = d['SAVNCPP'] / (d['AREA_ACR'] + SHIFT)
    d['helicity_organization'] = d['ABSNJZH'] / (d['TOTUSJH'] + SHIFT)

    return d

final_feature_cols = feature_cols + [
    'net_current_density',
    'helicity_organization'
]
train = prep(r"C:\Users\dell\Downloads\training_data_M5_24.csv")
test = prep(r"C:\Users\dell\Downloads\testing_data_M5_24.csv")
X_train_full = train[final_feature_cols].values
y_train_full = (train['Flare'] == 'P').astype(int).values

X_test = test[final_feature_cols].values
y_test = (test['Flare'] == 'P').astype(int).values
rng = np.random.RandomState(42)

idx_pos = np.where(y_train_full == 1)[0]
idx_neg = np.where(y_train_full == 0)[0]

idx_neg_s = rng.choice(idx_neg, size=len(idx_pos), replace=False)

idx = np.concatenate([idx_pos, idx_neg_s])
rng.shuffle(idx)

X_bal = X_train_full[idx]
y_bal = y_train_full[idx]

model = DecisionTreeClassifier(
    max_depth=8,
    min_samples_leaf=20,
    random_state=42
)

model.fit(X_bal, y_bal)
print("=== Feature Importances ===")

imp = pd.Series(
    model.feature_importances_,
    index=final_feature_cols
).sort_values(ascending=False)

print(imp.round(4))
print()
print("=== Top of Tree Structure (Depth = 3) ===")

print(
    export_text(
        model,
        feature_names=final_feature_cols,
        max_depth=3
    )
)
pred = model.predict(X_test)

test = test.copy()

test["pred"] = pred
test["actual"] = y_test

positives = test[test["actual"] == 1]

tp = positives[positives["pred"] == 1]
fn = positives[positives["pred"] == 0]

print()
print("True Positives (Caught):", len(tp))
print("False Negatives (Missed):", len(fn))
print()
print("=== Mean Feature Values: Caught vs Missed Flares (Raw 9 Features) ===")

comp = pd.DataFrame({
    "caught_mean": tp[feature_cols].mean(),
    "missed_mean": fn[feature_cols].mean(),
    "all_N_mean": test[test["actual"] == 0][feature_cols].mean()
})

print(comp.round(3))
