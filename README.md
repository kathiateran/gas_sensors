# Alcohol Classification from QCM Gas Sensors

I built this as a final project for my Machine Learning course in my M.S. in Computer Science. It compares four machine learning methods on a public dataset of gas sensor readings. The task is to tell which of five alcohols passed through a sensor from the sensor's response.

The slides with the code and results are in [GasSensorsKT.pdf](GasSensorsKT.pdf).

## Dataset

The data is the [Alcohol QCM Sensor Dataset](https://archive.ics.uci.edu/dataset/496/alcohol+qcm+sensor+dataset) from the UCI Machine Learning Repository (Adak, Lieberzeit, Jarujamrus and Yumusak, 2020; [doi:10.24432/C5KC7M](https://doi.org/10.24432/C5KC7M)), licensed under CC BY 4.0. The original files are in the `data/` folder.

- **Sensors:** five quartz crystal microbalance (QCM) sensors, QCM3, QCM6, QCM7, QCM10 and QCM12. Each one is built with a different mix of materials, so each responds differently.
- **Alcohols (the 5 classes):** 1-octanol, 1-propanol, 2-butanol, 2-propanol and 1-isobutanol.
- **Features:** 10 per row. Each gas is passed through at five air-to-gas ratios (0.799/0.201 to 0.400/0.600), and each sensor has two channels.
- **Size:** 25 rows per sensor, 125 in total.

The original files have one column per alcohol. I merged them into a single `Class` column (0–4) to make processing simpler.

## Approach

I treated each sensor as its own dataset, split it 80% training and 20% testing, and ran four methods on it:

| Method | Library | Settings |
|---|---|---|
| Support vector machine (SVM) | scikit-learn | Polynomial kernel (degree 3, C=1000) for QCM3, QCM7 and QCM12; linear kernel (C=1) for QCM6 and QCM10 |
| k-nearest neighbors (KNN) | scikit-learn | k=5, Euclidean distance |
| Hidden Markov model (HMM) | hmmlearn | Gaussian HMM, 5 components |
| Fuzzy c-means (FCM) | fuzzy-c-means | 5 clusters |

For each run I report training and test accuracy, the confusion matrix and a classification report (precision, recall, F1).

## Results

Test accuracy per sensor:

| Sensor | SVM | KNN | HMM | FCM |
|---|---|---|---|---|
| QCM3 | 100% | 100% | 60% | 20% |
| QCM6 | 100% | 100% | 20% | 20% |
| QCM7 | 100% | 100% | 40% | 20% |
| QCM10 | 100% | 100% | 20% | 20% |
| QCM12 | 100% | 100% | 20% | 40% |

SVM and KNN classified every test sample correctly on all five sensors. The one difference between them was KNN's training accuracy on QCM7: 95% instead of 100%.

### Bonus: all sensors together

In `Bonus_Project.ipynb` I combined the five sensors into one dataset of 125 rows and added univariate feature selection (`SelectKBest` with an F-test). This is harder, because the same alcohol reads differently on each sensor.

| Method | Test accuracy (25 samples) |
|---|---|
| SVM, linear kernel | 80% |
| KNN with min-max scaling | 76% |

## What I'd do differently

Looking back at this project, I'd change four things. I've since done all of them in `Improved_Evaluation.ipynb` (results in the next section).

- **Use cross-validation.** Each sensor has only 25 rows, so each test set has 5 samples. 100% means 5 out of 5, and that split happens to contain no 1-isobutanol at all. Repeated k-fold cross-validation gives a more reliable estimate.
- **Map clusters to classes before scoring HMM and FCM.** Both are unsupervised: they return cluster numbers, not alcohol labels. I compared those numbers to the labels directly, so their low scores are partly a numbering mismatch, not only weak models. Matching each cluster to its most likely class (for example, with the Hungarian algorithm) would give a fair comparison. I'd also fit the HMM on the training rows only; here it was fit on all rows.
- **Scale features for SVM and KNN in the per-sensor notebooks**, as I did in the bonus.
- **Let feature selection actually drop features.** In the bonus, `k=10` kept all 10 features, which is why the accuracy is the same with and without selection.

## Improved evaluation

`Improved_Evaluation.ipynb` re-runs the project with those changes. Every score is the mean of repeated stratified 5-fold cross-validation: 50 test folds, each with one sample of every alcohol. Two methods changed:

- The HMM is replaced by a **Gaussian mixture model**. These rows aren't a sequence, so an HMM's transition probabilities don't mean anything here. Without them, a Gaussian HMM is a Gaussian mixture.
- Fuzzy c-means is a short NumPy implementation of the same algorithm, so the notebook needs only scikit-learn and SciPy.

The notebook's saved outputs were produced by running its cells in order with a plain Python script, not in Jupyter; it hasn't been opened in Jupyter yet.

Per sensor, with clusters matched to alcohols before scoring:

| Sensor | SVM | KNN | Gaussian mixture | FCM |
|---|---|---|---|---|
| QCM3 | 100% | 100% | 100% | 100% |
| QCM6 | 100% | 100% | 100% | 60% |
| QCM7 | 100% | 100% | 94% | 68% |
| QCM10 | 100% | 100% | 100% | 100% |
| QCM12 | 100% | 100% | 94% | 100% |

All sensors combined (125 rows):

| Setup | Accuracy |
|---|---|
| SVM, original setup (linear, no scaling) | 90% |
| KNN, original setup (min-max scaling) | 90% |
| SVM with standard scaling, `C=1` | 66% |
| SVM with standard scaling, `C` tuned | 85% |
| KNN or SVM with tuned feature selection | about the same as without |
| Gaussian mixture or FCM, matched | 45–47% |

What I learned from it:

- **SVM and KNN really do reach 100% per sensor,** now across 50 test folds that include every alcohol.
- **The clustering methods weren't as weak as they first looked.** Most of their original 20–60% came from comparing unmatched cluster numbers with labels.
- **On the combined data, both original models were better than the single split showed:** about 90% each, against 80% and 76%.
- **Scaling has to be followed by retuning.** Standard scaling alone made the linear SVM worse, because `C=1` then regularizes much more strongly.
- **Feature selection doesn't help here,** and clustering doesn't work once the sensors are mixed.

## Repository layout

```
Q3/  Q6/  Q7/  Q10/  Q12/   ← one folder per sensor, one notebook per method
Bonus_Project.ipynb         ← all sensors combined, with feature selection
Improved_Evaluation.ipynb   ← the improved evaluation, with cross-validation
data/                       ← the five original CSV files from UCI
GasSensorsKT.pdf            ← slides with the code and results
```

## Run it

You need Python and Jupyter.

**Improved evaluation:** install `pandas numpy scipy scikit-learn matplotlib`, then open `Improved_Evaluation.ipynb` from the repository folder and run it. It reads the CSV files in `data/`.

**Original notebooks:** they need Python 3.7 or later, plus `seaborn hmmlearn fuzzy-c-means`.

1. In each file in `data/`, merge the five alcohol columns into one `Class` column (0 = 1-octanol, 1 = 1-propanol, 2 = 2-butanol, 3 = 2-propanol, 4 = 1-isobutanol), and save it with commas as separators.
2. Change the `read_csv` path in each notebook to where you saved the files (the notebooks use a path on my laptop), then run the notebook.
