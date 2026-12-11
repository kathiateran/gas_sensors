# Alcohol Classification from QCM Gas Sensors

I built this as a final project for my Machine Learning course in my M.S. in Computer Science. It compares four machine learning methods on a public dataset of gas sensor readings. The task is to tell which of five alcohols passed through a sensor from the sensor's response.

The slides with the code and results are in [GasSensorsKT.pdf](GasSensorsKT.pdf).

## Dataset

The data is the [Alcohol QCM Sensor Dataset](https://archive.ics.uci.edu/dataset/496/alcohol+qcm+sensor+dataset) from the UCI Machine Learning Repository (Adak, Lieberzeit, Jarujamrus and Yumusak, 2020).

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

- **Use cross-validation.** Each sensor has only 25 rows, so each test set has 5 samples. 100% means 5 out of 5, so k-fold cross-validation would give a more reliable estimate.
- **Map clusters to classes before scoring HMM and FCM.** Both are unsupervised: they return cluster numbers, not alcohol labels. I compared those numbers to the labels directly, so their low scores are partly a numbering mismatch, not only weak models. Matching each cluster to its most likely class (for example, with the Hungarian algorithm) would give a fair comparison. I'd also fit the HMM on the training rows only; here it was fit on all rows.
- **Scale features for SVM and KNN in the per-sensor notebooks**, as I did in the bonus.
- **Let feature selection actually drop features.** In the bonus, `k=10` kept all 10 features, which is why the accuracy is the same with and without selection.

## Repository layout

```
Q3/  Q6/  Q7/  Q10/  Q12/   ← one folder per sensor, one notebook per method
Bonus_Project.ipynb         ← all sensors combined, with feature selection
GasSensorsKT.pdf            ← slides with the code and results
```

## Run it

You need Python 3.7 or later and Jupyter.

1. Install the libraries: `pip install pandas numpy scikit-learn matplotlib seaborn hmmlearn fuzzy-c-means`
2. Download the dataset from the [UCI page](https://archive.ics.uci.edu/dataset/496/alcohol+qcm+sensor+dataset). The CSV files aren't in this repo.
3. In each CSV, merge the five alcohol columns into one `Class` column (0 = 1-octanol, 1 = 1-propanol, 2 = 2-butanol, 3 = 2-propanol, 4 = 1-isobutanol).
4. Change the `read_csv` path in each notebook to where you saved the files (the notebooks use a path on my laptop), then run the notebook.
