# Solar Flare Prediction using Machine Learning on SDO/HMI Active-Region Parameters

AE-1007 project by Divya Yadav.

This project looks at solar flares from three angles: the **physics** of how flares store and release energy, a **machine-learning model** that predicts whether an active region will flare, and an **astrophotography** exercise processing images of the Andromeda galaxy (M31).

## Repository contents

| File | Description |
|---|---|
| `AE-1007_Divya_Yadav.pdf` | Full project report (image processing, theory module, ML results) |
| `AE-1007_Divya_Yadav.py` | Python code for the flare-prediction pipeline |

## 1. Theoretical module: solar flare mechanics

Written explanations, built around everyday analogies, covering:

- **Energy storage and release:** how twisted coronal magnetic fields store free energy (bent-ruler analogy) and release it through magnetic reconnection as heat, accelerated particles and coronal mass ejections (CMEs).
- **Space-weather impacts:** ionospheric disturbance, energetic particles hitting satellites, and geomagnetic storms (for example the 1989 Hydro-Québec blackout and the February 2022 Starlink losses).
- **Eruption instabilities:** the kink instability (rubber-band analogy) and the torus instability (beach-ball analogy), and why they decide whether a flare is confined or eruptive.
- **Photosphere vs corona:** how photospheric motions inject energy into the corona, and what plasma beta says about which one is in control.
- **Reading active-region "warning signs":** comparing two regions using `R_VALUE`, `TOTPOT`, `TOTUSJH` and `TOTUSJZ`, and why the exact timing of a flare is still hard to predict.

## 2. Flare prediction with machine learning

### Data

- Nine SDO/HMI active-region (SHARP) parameters, all scaled to the range [-1, 1]:
  `USFLUX`, `TOTUSJH`, `TOTUSJZ`, `MEANALP`, `R_VALUE`, `TOTPOT`, `SAVNCPP`, `AREA_ACR`, `ABSNJZH`
- Raw training file: 200,842 rows covering 272 NOAA active regions (275 HARP numbers). It contained 65,808 "padding" rows with identical all-zero features, which were removed.
- After cleaning: **135,034 training rows** (123,840 no-flare, 11,194 flare, roughly an 11:1 imbalance). The test set has 15,004 rows, of which only 1.54% are flares.
- The dataset is not included in this repository.

### Approach

1. **Exploratory analysis:** feature distributions (mostly right-skewed), boxplots by class, and a correlation matrix. The features form two tightly correlated groups: `USFLUX`/`TOTUSJH`/`TOTUSJZ`/`AREA_ACR` and `SAVNCPP`/`ABSNJZH`.
2. **Class-imbalance handling:** compared no resampling, `class_weight="balanced"`, random undersampling and random oversampling.
3. **Feature engineering:** tested six derived features. The final models use the 9 original features plus two derived ones, `net_current_density` and `helicity_organization`.
4. **Models:** Decision Tree, Random Forest, AdaBoost, Gradient Boosting and XGBoost. Hyperparameters were tuned with `StratifiedGroupKFold` (grouped by active region) using F1 as the score, with the training data undersampled to a 1:1 ratio.

### Results

**Imbalance handling** (9 original features, cross-validated on the training set):

| Strategy | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline | 0.898 | 0.244 | 0.089 | 0.108 | 0.737 |
| Class weight = balanced | 0.903 | 0.206 | 0.060 | 0.086 | 0.711 |
| Random undersampling | 0.869 | 0.161 | **0.147** | **0.148** | 0.719 |
| Random oversampling | 0.906 | 0.194 | 0.046 | 0.068 | 0.706 |

Adding the six engineered features did not help (ROC-AUC 0.728 with 9 features vs 0.723 with 15).

**Held-out test set:**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.915 | 0.046 | **0.229** | **0.077** | **0.786** |
| Random Forest | 0.941 | 0.019 | 0.056 | 0.028 | 0.748 |
| AdaBoost | 0.930 | 0.020 | 0.074 | 0.031 | 0.752 |
| Gradient Boosting | 0.922 | 0.020 | 0.082 | 0.032 | 0.710 |
| XGBoost | 0.931 | 0.012 | 0.043 | 0.019 | 0.642 |

### Key findings

- **Accuracy is misleading here.** A model that always predicts "no flare" already scores about 92% accuracy on the training distribution, so recall, F1 and ROC-AUC matter more.
- **Undersampling gave the best recall and F1** of the imbalance strategies tried.
- **The tuned Decision Tree was the best model** on the test set (ROC-AUC 0.786), catching 53 of 231 flares. The more complex ensembles had higher accuracy but caught fewer flares.
- **Most important features:** `TOTUSJH` (0.36) and `R_VALUE` (0.17), followed by `TOTPOT` (0.11) and `AREA_ACR` (0.10). This agrees with the physics in the theory module: twisted, current-carrying fields sitting on a sharp polarity boundary are the most flare-prone.

### Limitations

- Precision is low (under 5% on the test set), so the model produces many false alarms.
- The test set has a much lower flare rate (1.5%) than the training set (8.3%), which hurts performance.
- Each row is a single snapshot of an active region. The model uses no time-evolution information, which is a natural next step.

## 3. Andromeda image processing

Processing of Andromeda (M31) astrophotography frames, from raw, almost featureless exposures to a final image showing the galaxy's disc and its companion galaxies. Tone stretching and curves adjustments were done in GIMP. Screenshots of the workflow are in the report.

## How to run

```bash
pip install numpy pandas scikit-learn xgboost matplotlib
python AE-1007_Divya_Yadav.py
```

Before running, edit the `train` and `test` file paths near the top of the script so they point to your own copies of the training and testing CSV files.

## Tech stack

Python, NumPy, pandas, scikit-learn, XGBoost, Matplotlib, GIMP

## License

Released under the MIT License. See [LICENSE](LICENSE).
