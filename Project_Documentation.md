# Data Mining Project — Comprehensive Documentation

> **All-in-One Beginner-to-Defense Study Guide (MVP Edition)**
> Designed so anyone can study **from zero** without needing to open the 148-page lab slides (`DM_allSections_merged.pdf`). Every chapter follows the same clear flow: **Concept & Theory → Mathematical Formula → Mini Hand-Worked Example on Our Project's Data → Full Notebook Implementation & Verified Results**, followed by 32 Oral Defense Q&As and a complete Course Lab Syntax & Formulas Cheat Sheet.

---

## Project Overview & Requirements Traceability Matrix

The project evaluation totals **20 Marks**: **16 Marks** for technical implementation across three Data Mining tasks and **4 Marks** for individual oral defense questions.

| Rubric Item (`DM Task Updated.pdf`) | Marks | Task 1: Classification (`heart_disease_classification.ipynb`) | Task 2: Regression (`RegressionModels.ipynb`) | Task 3: Association Rules (`market_basket_analysis.ipynb`) |
| :--- | :---: | :--- | :--- | :--- |
| **A. Dataset** | 2 | `heart_disease_class.csv` (8,000 rows → 7,915 clean) | Official UCI Student Performance (`student-mat.csv` + `student-por.csv` = 1,044 students, Target: `G3`) | `Online Retail.xlsx` — UCI (541,909 rows → 522,713 clean) |
| **B. Preprocessing** | 4 | Drop `id` & 85 duplicates, replace impossible `0`s in `chol`/`trestbps` with `NaN`, IQR outlier capping on Train, `SimpleImputer`, `OneHotEncoder`, `RobustScaler`, class balance check & `class_weight='balanced'`, `SelectKBest` | Duplicate & missing-value audit + production `SimpleImputer` in Pipeline, IQR outlier capping on `absences` (Train only, 46 capped), `OneHotEncoder(drop='first')`, `StandardScaler`, `SelectKBest(k=15)` | Remove missing descriptions, duplicates, `'C'` cancellations, `Quantity/UnitPrice <= 0`, extra spaces, non-product items (`POSTAGE`, etc.), Basket Size IQR check, One-Hot Boolean matrix |
| **C. Split / CV** | 1 | `80/20 Stratified Split` + `5-Fold Stratified CV` | `80/20 Train/Test Split` (835 / 209) + leak-free `5-Fold CV` inside `Pipeline` | `80/20 Temporal Split` of France invoices (306 Train / 77 Test) |
| **D. Predict New Values** | 2 | Predictions + disease probability for 2 brand-new patients (High-Risk & Healthy) | Final score (`G3`) predictions for 3 brand-new student profiles + 5 Test samples | `recommend_products()` tested on single-item and multi-item new customer baskets |
| **E. Predicted vs Actual** | 2 | `Confusion Matrix` + `Actual vs Predicted` class count bar chart | `Actual vs Predicted G3` scatter plot ($y=x$) + `Residuals` plot | Grouped bar chart: `Predicted Confidence (Train 80%)` vs `Actual Confidence (Test 20%)` |
| **F. Evaluation Metrics** | 3 | `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix`, `ROC-AUC` | `MSE`, `RMSE`, `MAE`, `R² Score`, `5-Fold CV R²` | `Support`, `Confidence`, `Lift` (evaluated on Train & Test) |
| **G. Visualizations** | 2 | EDA distributions, Correlation Heatmap, Outliers Boxplot, Model Comparison, ROC Curves, Feature Importance | `G3` distribution, Study Time & Failures boxplots, Heatmap, `absences` Outliers Boxplot, Top 15 Features, Model Comparison | Cleaning Impact, Basket Size distribution, Top 10 Products, Support vs Confidence, Top 10 Rules |

---

# Chapter 1: Core Theoretical Foundation (Labs 2, 3 & 4 Summary)

## 1.1 Machine Learning Process (Lab 2)
Every supervised data mining workflow follows three sequential phases:
1. **Data Pre-Processing:** Import the dataset → Clean missing/noisy/duplicate values → Split into Training and Testing sets.
2. **Modeling:** Build the model → Train (`fit`) on the Training set → Make predictions (`predict`).
3. **Evaluation:** Compute task-specific performance metrics → Compare models and select the best performer.

## 1.2 Data Preprocessing Steps (Labs 2 & 3)
1. **Core Libraries:**
   - `NumPy`: Fast numerical arrays and linear algebra operations.
   - `Pandas` (*Panel Data*): Tabular data loading (`read_csv`, `read_excel`), indexing (`iloc`), cleaning, and exploration.
   - `Matplotlib` & `Seaborn`: Static and statistical data visualizations (histograms, scatter plots, heatmaps, boxplots).
   - `Scikit-Learn (sklearn)`: Unified API for preprocessing, pipelines, model training, cross-validation, and metrics.
2. **Separating Features & Target:** Independent variables / Features (`X`) are separated from the Dependent variable / Target (`y`).
3. **Handling Missing Values (`SimpleImputer`):**
   - `mean`: Suitable for symmetric numerical distributions without extreme outliers.
   - `median`: Robust against skewed distributions and outliers (used in our Classification & Regression pipelines).
   - `most_frequent` (Mode): Standard choice for categorical features.
   - `constant`: Replaces missing entries with a fixed tag such as `'Missing'` or `'None'`.
   - **Rule (`fit` vs `transform`):** Always call `fit()` / `fit_transform()` on **Training data ONLY**, and call `transform()` on **Test data** to prevent **Data Leakage**.
4. **Encoding Categorical Data:**
   - Machine learning algorithms require numerical inputs. Categorical variables fall into two types:
     - **Ordinal Data:** Categories have a natural rank/order (e.g., student weekly study time `1: <2h < 2: 2–5h < 3: 5–10h < 4: >10h`, or parent education `Medu: 0..4`) → encoded using **Ordinal Encoding**.
     - **Nominal Data:** Categories have no intrinsic order (e.g., chest pain type `cp`, student `subject`, parent job `Mjob`) → encoded using **One-Hot Encoding** via `ColumnTransformer`, creating binary **Dummy Variables** (`0` = absent, `1` = present).
   - **Avoiding the Dummy Variable Trap:** Passing `drop='first'` drops one redundant column per nominal feature so linear models do not suffer from perfect **Multicollinearity**.
   - **Dependent Variable Encoding:** Categorical targets (e.g., `Yes`/`No`) are encoded using `LabelEncoder` or direct binary mapping `(num > 0).astype(int)`.
5. **Splitting & Cross-Validation:**
   - **Train/Test Split (80/20):** `train_test_split(X, y, test_size=0.2, random_state=42)` holds out 20% of data unseen until final evaluation. For classification, `stratify=y` preserves exact class proportions.
   - **5-Fold Cross-Validation:** Divides the training set into 5 equal folds; trains 5 times (each time holding out 1 fold for validation) and averages the score to guarantee generalization stability.
6. **Feature Scaling (Lab 3):**
   - **Why Scale?** **Gradient-Descent models** (`Linear Regression`, `Logistic Regression`) and **Distance-Based models** (`KNN`, `SVM`, `K-Means`) are heavily dominated by large-scale features (e.g., Salary vs Age). **Tree-Based models** (`Decision Trees`, `Random Forest`) are scale-invariant, yet placing scaling inside a unified `Pipeline` guarantees fair comparison across all models.

| Scaling Method | Mathematical Formula | Output Range | Distribution Shape & Outliers | Best Used When |
| :--- | :---: | :---: | :--- | :--- |
| **Normalization (Min-Max)** | $$X_{\text{new}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}}$$ | $[0, 1]$ | **Preserves** original shape & exact relative relationships, but **highly sensitive** to outliers | Non-Gaussian features without extreme outliers (e.g., pixel intensities, bounded scores) |
| **Standardization (`StandardScaler`)** | $$X' = \frac{X - \mu}{\sigma}$$ | Mean $= 0$, Std $= 1$ (unbounded) | Centers around zero with unit variance (**does not** require fixed bounds; **less sensitive** to outliers) | Features are approximately Gaussian (used in our Student Performance Regression pipeline) |
| **Robust Scaling (`RobustScaler`)** | $$X_{\text{scaled}} = \frac{X - \text{Median}}{\text{IQR}}$$ | Centered around Median | **Very low sensitivity** to outliers because Median and IQR ignore extreme tails | Medical/financial data with outliers (used in our Heart Disease Classification pipeline) |

#### Worked Example 1 (Lab 3): Why Feature Scaling Matters — 3 Sample Heart Disease Patients
Consider 3 patients from our Heart Disease domain with two features on very different scales (`age` in years vs `chol` in mg/dL):

| Patient | Raw `age` | Raw `chol` | Min-Max Scaled `age` ($\min=40, \max=60$) | Min-Max Scaled `chol` ($\min=180, \max=300$) |
| :--- | :---: | :---: | :---: | :---: |
| **Patient A** | `60` | `300` | `(60 - 40) / 20 = 1.00` | `(300 - 180) / 120 = 1.00` |
| **Patient B** | `50` | `240` | `(50 - 40) / 20 = 0.50` | `(240 - 180) / 120 = 0.50` |
| **Patient C** | `40` | `180` | `(40 - 40) / 20 = 0.00` | `(180 - 180) / 120 = 0.00` |

- **Euclidean Distance Between Patient A and Patient B *Before* Scaling:**
  $$d_{\text{raw}}(A, B) = \sqrt{(60 - 50)^2 + (300 - 240)^2} = \sqrt{100 + 3600} = \sqrt{3700} \approx 60.83$$
  Notice that `chol` contributes **97.3%** of the squared distance (`3600 / 3700`) purely because its numerical scale is larger — effectively drowning out `age` in KNN!
- **Euclidean Distance *After* Min-Max Scaling:**
  $$d_{\text{scaled}}(A, B) = \sqrt{(1.00 - 0.50)^2 + (1.00 - 0.50)^2} = \sqrt{0.25 + 0.25} = \sqrt{0.50} \approx 0.71$$
  Now both `age` and `chol` contribute equally (**50% / 50%**), allowing KNN and Logistic Regression to learn fair weights across all clinical measurements.

> **Zero-Data-Leakage Guarantee:** Every statistical step (`SimpleImputer`, `Scaler`, `OneHotEncoder`, `SelectKBest`) is wrapped inside a `sklearn.pipeline.Pipeline`. That ensures parameters are learned strictly inside `X_train` (and inside each fold during `5-Fold CV`) and only applied via `transform()` to `X_test`.

## 1.3 Handling Imbalanced Datasets (Lab 4)
- **The Problem:** When one class dominates (e.g., 95% Healthy vs 5% Diseased), a naive classifier predicting "Healthy" for everyone achieves **95% Accuracy** while completely failing to identify the minority class (**Recall = 0%**).
- **Three Solutions Taught in Lab 4:**
  1. **Proper Evaluation Metrics:** Rely on `Precision`, `Recall`, `F1-Score`, and `ROC-AUC` rather than `Accuracy` alone.
  2. **Resampling:**
     - **Undersampling:** Randomly drops majority-class rows (risk: information loss).
     - **Oversampling:** Duplicates minority-class rows with replacement via `sklearn.utils.resample(..., replace=True)`.
  3. **Algorithmic Techniques:**
     - **SMOTE (Synthetic Minority Oversampling Technique):** Uses KNN to interpolate synthetic minority examples along line segments between nearby minority instances.
     - **Class Weighting (`class_weight='balanced'`):** Penalizes minority-class misclassifications more heavily inside the loss function — ideal for mild imbalance (such as our Heart Disease dataset: 55.39% vs 44.61%).

---

# Chapter 2: Task 1 — Heart Disease Prediction (Classification)

**Notebook:** `heart_disease_classification.ipynb` | **Dataset:** `heart_disease_class.csv`

## 2.1 Theoretical Background & Algorithms (Lab 6)
**Classification** predicts a discrete class label (`0 = Healthy`, `1 = Heart Disease`) rather than a continuous number. We benchmarked **5 diverse classifiers**, directly incorporating both **Lab 6** algorithms alongside top ensemble models:

1. **K-Nearest Neighbors (`KNN` — Lab 6):**
   - Non-parametric supervised classifier assuming similar patients lie close together in feature space.
   - **4-Step Algorithm:** (1) Choose $K$ neighbors ($K=5$), (2) compute Euclidean distance (`metric='minkowski', p=2`): $d(p,q) = \sqrt{\sum (p_i - q_i)^2}$, (3) count classes among the $K$ nearest neighbors, (4) assign the majority class.
2. **Gaussian Naive Bayes (`GaussianNB` — Lab 6):**
   - Probabilistic classifier assuming conditional independence between features given the class.
   - **Workflow:** Frequency table → Likelihood table → Posterior probability via **Bayes' Theorem**:
     $$P(c \mid x) = \frac{P(x \mid c)\, P(c)}{P(x)}, \qquad P(c \mid X) = P(x_1 \mid c) \times P(x_2 \mid c) \times \dots \times P(x_n \mid c) \times P(c)$$
3. **Logistic Regression:** Linear model mapping weighted features into probabilities via the **Sigmoid** function: $\sigma(z) = \frac{1}{1 + e^{-z}}$.
4. **Random Forest Classifier:** Bagging ensemble of 200 independent decision trees taking majority votes to reduce variance and prevent overfitting.
5. **Gradient Boosting Classifier:** Sequential boosting ensemble where each new tree learns to correct residual errors made by previous trees.

#### Worked Example 2 (Lab 6): Step-by-Step Naive Bayes on 10 Sample Heart Patients
Suppose we have 10 patients classified by a single clinical feature (`Chest Pain Type`) and we want to classify a brand-new patient presenting with **`Asymptomatic`** chest pain:

| Chest Pain Type | Heart Disease (`Yes`) | Healthy (`No`) | Row Total |
| :--- | :---: | :---: | :---: |
| **`Asymptomatic`** | `5` | `1` | `6` |
| **`Non-Anginal`** | `1` | `3` | `4` |
| **Column Total** | **`6`** (`Prior = 6/10 = 0.60`) | **`4`** (`Prior = 4/10 = 0.40`) | **`10`** |

1. **Likelihood Table:**
   - $P(\text{Asymptomatic} \mid \text{Disease}) = \frac{5}{6} \approx 0.833$, $\quad P(\text{Asymptomatic} \mid \text{Healthy}) = \frac{1}{4} = 0.250$, $\quad P(\text{Asymptomatic}) = \frac{6}{10} = 0.60$.
2. **Apply Bayes' Theorem (Posterior Probabilities):**
   $$P(\text{Disease} \mid \text{Asymptomatic}) = \frac{(5/6) \times 0.60}{0.60} = \frac{5}{6} = 0.833 \; (83.3\%)$$
   $$P(\text{Healthy} \mid \text{Asymptomatic}) = \frac{(1/4) \times 0.40}{0.60} = \frac{1}{6} = 0.167 \; (16.7\%)$$
3. **Decision:** Because $0.833 > 0.167$, Naive Bayes predicts **Heart Disease (`1`)**. In our full notebook below, `GaussianNB` applies this exact probabilistic rule across all 26 clinical features on 6,332 training patients.

## 2.2 Classification Evaluation Metrics & Formulas
All classification metrics derive from the **Confusion Matrix**:
- **TP (True Positive):** Diseased patient correctly predicted as Diseased.
- **TN (True Negative):** Healthy patient correctly predicted as Healthy.
- **FP (False Positive — Type I Error):** Healthy patient incorrectly flagged as Diseased.
- **FN (False Negative — Type II Error):** Diseased patient missed and predicted as Healthy (**most dangerous medically!**).

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \qquad \text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}$$

$$F_1\text{-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

- **ROC-AUC:** Area Under the Receiver Operating Characteristic curve (`True Positive Rate` vs `False Positive Rate` across all decision thresholds). `1.0` = perfect separation; `0.5` = random guessing.

## 2.3 Implementation Walkthrough & Verified Results

### A. Data Cleaning, EDA & Class Balance Audit (Steps 1 & 2)
- Raw dataset: **8,000 rows × 16 columns**. Dropped non-informative `id` column and removed **85 exact duplicate rows** → **7,915 clean rows × 15 columns**.
- Replaced medically impossible `0` values in cholesterol (`chol`) and resting blood pressure (`trestbps`) with `NaN` so they are properly imputed later.
- **Class Balance Check (Lab 4):** Target binarized as `y = (num > 0).astype(int)` → **4,384 Heart Disease (55.39%)** vs **3,531 Healthy (44.61%)** — proportion **1.24 : 1** (mild imbalance addressed via stratified splitting and `class_weight='balanced'`).

![Heart Disease EDA Distributions](screenshots/cls_01_eda_distributions.png)

![Heart Disease Numerical Correlation Heatmap](screenshots/cls_02_correlation_heatmap.png)

### B. Stratified Split, Outlier Capping & Pipeline (Steps 3 & 4)
- Performed **80/20 Stratified Split** first: **6,332 Train** / **1,583 Test**.
- Computed IQR outlier bounds (`Q1 − 1.5·IQR` to `Q3 + 1.5·IQR`) strictly on `X_train` for continuous columns (`age`, `trestbps`, `chol`, `thalch`, `oldpeak`), stored in `iqr_bounds`, and applied identically to `X_train`, `X_test`, and new patients.
- Built a unified `ColumnTransformer`:
  - **6 Numerical Features:** `SimpleImputer(strategy='median')` + `RobustScaler()`.
  - **8 Categorical Features:** `SimpleImputer(constant='Missing')` + `OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)` → **26 total encoded features** (`sparse_output=False` is required for `GaussianNB`).

![Before vs After IQR Outlier Capping on Heart Disease Features](screenshots/cls_03_outliers_boxplot.png)

### C. Model Comparison & Feature Selection (Steps 5 & 6)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Best)** | **0.9931** | **0.9977** | **0.9897** | **0.9937** | **0.9994** | **0.9992** |
| **KNN (Lab 6)** | 0.9899 | 0.9954 | 0.9863 | 0.9908 | 0.9984 | 0.9970 |
| **Gradient Boosting** | 0.8913 | 0.8921 | 0.9145 | 0.9032 | 0.9560 | 0.9577 |
| **Logistic Regression** | 0.8212 | 0.8511 | 0.8210 | 0.8358 | 0.9130 | 0.9221 |
| **Naive Bayes (Lab 6)** | 0.8155 | 0.8520 | 0.8073 | 0.8290 | 0.8953 | 0.8960 |

> **Key Scientific Insight (Why RF & KNN reached ~99% while Logistic Regression & Naive Bayes scored ~82%):**
> Identical Test and 5-Fold CV scores (`0.9994` vs `0.9992`) prove **zero overfitting and zero data leakage**. Because `heart_disease_class.csv` (8,000 rows) is an expanded version of the UCI Heart Disease dataset, records form tight non-linear local clusters. Tree ensembles (`Random Forest`) and distance-based local learners (`KNN`) capture these non-linear clusters accurately, whereas linear/parametric classifiers (`Logistic Regression`, `GaussianNB`) fit simpler global boundaries.

- **Feature Selection Experiment (`SelectKBest(f_classif, k=12)`):** Reducing features from 26 to Top 12 preserved **95.51% Accuracy** and **0.9848 ROC-AUC**, proving that the top clinical features (`oldpeak`, `thalch`, `age`, `chol`, `cp_asymptomatic`, `exang`) carry the majority of predictive signal while the full 26-feature pipeline achieves peak accuracy (**99.31%**).

![Classification Models Comparison Bar Chart](screenshots/cls_04_model_comparison.png)

![Top 10 Most Important Medical Features (Random Forest)](screenshots/cls_05_feature_importance.png)

### D. Detailed Evaluation & Predicting New Patients (Steps 7 & 8)
- **Confusion Matrix (Random Forest on 1,583 Test Patients):** `TN = 704`, `TP = 868`, `FP = 2`, `FN = 9` (**1,572 / 1,583 correct**, medical `Recall = 98.97%`).
- **Brand-New Patients Prediction (Requirement D):**
  - **Patient 1 (High-Risk Profile:** Age 62, Male, `asymptomatic` chest pain, `chol = 290`, `trestbps = 160`, `oldpeak = 2.8`) → Predicted **Heart Disease (1)** with **99.50%** probability.
  - **Patient 2 (Low-Risk Profile:** Age 38, Female, `non-anginal`, `chol = 195`, `trestbps = 118`, `oldpeak = 0.0`) → Predicted **Healthy (0)** with **0.00%** disease probability.

![Confusion Matrix, ROC Curves Comparison, and Actual vs Predicted](screenshots/cls_06_evaluation_plots.png)

---

# Chapter 3: Task 2 — Student Performance Prediction (Regression #3)

**Notebook:** `RegressionModels.ipynb` | **Dataset:** Official UCI Student Performance (`student-mat.csv` + `student-por.csv` — Target: `G3`)

## 3.1 Theoretical Background & Algorithms (Lab 5)
**Regression** models the statistical relationship between study, academic, and demographic variables and a continuous real-valued target (`G3`, final exam score on a `0–20` scale).

- **Prediction vs Forecasting (Lab 5 Distinction):**
  - **Prediction** estimates an unknown continuous outcome from non-time attributes (our task: predicting a student's final grade `G3` from `G1`, `G2`, `studytime`, `failures`, and `absences`).
  - **Forecasting** is a specialized regression case where the independent variable ($X$) is **Time** (e.g., forecasting next year's enrollment or monthly revenue).
- **The 6 Core Regression Families (Lab 5):** Simple Linear Regression, Multiple Linear Regression, Polynomial Regression (curves), Support Vector Regression (SVR), Decision Tree Regression, and Random Forest Regression — complemented in our benchmark by regularized **Ridge ($L_2$)**, **Lasso ($L_1$)**, and **Gradient Boosting** regressors:

1. **Simple Linear Regression:**
   $$Y_i = \beta_0 + \beta_1 X_i$$
   where $\beta_0$ is the y-intercept and $\beta_1$ is the slope (change in $Y$ per 1-unit increase in $X$; a **steep slope** indicates high sensitivity to $X$, while a **gentle slope** indicates gradual change).
2. **Ordinary Least Squares (OLS):** Finds optimal parameters by minimizing the sum of squared residuals ($\varepsilon_i = y_i - \hat{y}_i$):
   $$\min \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
3. **Multiple Linear Regression (MLR):** Extends the model to $p$ features:
   $$\hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_p x_p$$
4. **Ridge ($L_2$) & Lasso ($L_1$) Regression:** Add regularization penalties to prevent overfitting and stabilize correlated predictors (such as `G1` and `G2`):
   - **Ridge ($L_2$):** Adds $\alpha \sum \beta_j^2$, shrinking correlated coefficients smoothly.
   - **Lasso ($L_1$):** Adds $\alpha \sum |\beta_j|$, driving noisy/weak feature weights directly to zero (built-in sparse feature selection).
5. **Random Forest & Gradient Boosting Regressors:** Non-linear tree ensembles that combine predictions across multiple decision trees.

#### Worked Example 3 (Lab 5): Slope, Residuals & Error Metrics on 3 Sample Students
Suppose a simple linear model predicts final exam score (`G3`) from second-period grade (`G2`) using $\hat{G}_3 = 0.5 + 0.95 \times G_2$ (intercept $\beta_0 = 0.5$, steep positive slope $\beta_1 = 0.95$ — each extra point in `G2` adds **+0.95 points** to predicted `G3`):

| Sample Student | Second-Period `G2` | Actual Final `G3` ($y_i$) | Predicted $\hat{y}_i = 0.5 + 0.95 G_2$ | Residual ($\varepsilon_i = y_i - \hat{y}_i$) | Squared Error ($\varepsilon_i^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Student 1** | `10` | `10` | `10.0` | `0.0` | `0.00` |
| **Student 2** | `14` | `15` | `13.8` | `+1.2` | `1.44` |
| **Student 3** | `18` | `17` | `17.6` | `-0.6` | `0.36` |

- **Manual Metric Calculation:**
  $$\text{MAE} = \frac{|0.0| + |1.2| + |-0.6|}{3} = 0.60 \text{ pts}, \qquad \text{MSE} = \frac{0.00 + 1.44 + 0.36}{3} = 0.60, \qquad \text{RMSE} = \sqrt{0.60} \approx 0.77 \text{ pts}$$
  In our full notebook below, `Lasso Regression` generalizes this exact linear principle across the top 15 selected features of all **1,044 students**, achieving **MAE = 0.90 pts** and **$R^2 = 0.8121$**.

## 3.2 Regression Evaluation Metrics & Formulas
- **MSE (Mean Squared Error):** Penalizes large prediction errors heavily:
  $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
- **RMSE (Root Mean Squared Error):** Same unit as the target (**grade points out of 20**) for intuitive interpretation:
  $$\text{RMSE} = \sqrt{\text{MSE}}$$
- **MAE (Mean Absolute Error):** Average absolute grade point error: $\text{MAE} = \frac{1}{n} \sum |y_i - \hat{y}_i|$.
- **$R^2$ Score (Coefficient of Determination):** Proportion of variance in final score `G3` explained by the model (`1.0` = perfect fit):
  $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

## 3.3 Implementation Walkthrough & Verified Results

### A. Dataset Loading, EDA & Correlations (Steps 1 & 2)
- Combined both official UCI files — `student-mat.csv` (**395 Math students**) and `student-por.csv` (**649 Portuguese students**) — with a `subject` indicator column → **1,044 students × 34 columns**.
- Target `G3` ranges from **0 to 20** (Mean = **11.34**, Median = **11.0**). A small spike at `G3 = 0` represents students who missed or dropped out before the final exam.
- Strongest numerical correlations with `G3`: second-period grade `G2` ($r = +0.91$), first-period grade `G1` ($r = +0.81$), past class failures `failures` ($r = -0.38$), mother's education `Medu` ($r = +0.20$), weekly study time `studytime` ($r = +0.16$), and father's education `Fedu` ($r = +0.16$).

![Student Final Score Distribution, Study Time, and Past Failures](screenshots/reg_01_eda_distributions.png)

![Top 10 Correlated Numerical Features with Student Final Score G3](screenshots/reg_02_correlation_heatmap.png)

### B. Leak-Free Cleaning, Outlier Capping & Feature Selection (Steps 3, 4 & 5)
- Verified **0 exact duplicates** and **0 raw missing values**; kept `SimpleImputer(median/most_frequent)` inside the `Pipeline` as production best practice so future unseen student records with missing values never fail.
- Performed **80/20 Train/Test Split** first: **835 Train** / **209 Test**.
- **Outliers Detection & Capping (`absences`):** School absences range from `0` up to `75` days. Computed IQR bounds strictly on `X_train['absences']` (`Upper Bound = 15.0 days`), capping **46 extreme absence records** in Train and applying the exact same bounds to Test and new student profiles (Zero Data Leakage).
- Wrapped `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerical features; `SimpleImputer` + `OneHotEncoder(drop='first')` for categorical features) + `SelectKBest(f_regression, k=15)` + `Regressor` inside a single `Pipeline`, ensuring leak-free `5-Fold Cross-Validation`.

![Train Absences Before vs After IQR Outlier Capping](screenshots/reg_03_outliers_boxplot.png)

![Top 15 Selected Features Using SelectKBest (f_regression)](screenshots/reg_04_selected_features.png)

### C. Regression Model Comparison & Diagnostics (Steps 6 & 7)

| Model | MSE | RMSE (pts / 20) | MAE (pts / 20) | R² Score (Test) | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Lasso Regression (Best)** | **2.9044** | **1.7042** | **0.9000** | **0.8121** | **0.8417** |
| **Linear Regression** | 2.9811 | 1.7266 | 0.9578 | 0.8072 | 0.8404 |
| **Ridge Regression** | 3.0015 | 1.7325 | 0.9618 | 0.8059 | 0.8404 |
| **Gradient Boosting** | 3.3986 | 1.8435 | 1.0072 | 0.7802 | 0.8273 |
| **Random Forest** | 3.4006 | 1.8441 | 1.0321 | 0.7801 | 0.8185 |

> **Why did Lasso Regression ($R^2 = 0.8121$, `CV R² = 0.8417`, `MAE = 0.90`) outperform Tree Ensembles?**
> First, final exam grades follow a strong linear progression from prior period grades (`G1`, `G2`), study habits, and past failures. Second, Lasso's $L_1$ penalty zeros out weak demographic noise features, preventing overfitting on 1,044 students and lowering average prediction error to under **1 grade point** (`MAE = 0.90 / 20`). In the Residuals plot, almost all predictions lie tightly along $y = x$, with the few large negative residuals corresponding to students who passed midterms (`G1, G2 ~ 6–10`) but missed the final exam (`Actual G3 = 0`).

![Regression Models Comparison by R2 Score and RMSE](screenshots/reg_05_model_comparison.png)

![Lasso Regression: Actual vs Predicted Final Score G3 and Residuals Plot](screenshots/reg_06_actual_vs_pred.png)

### D. Predicting Brand-New Students (Step 8 — Requirement D)
We passed **3 brand-new hypothetical student profiles** through the complete `Lasso Regression` pipeline:

| Student Profile | Subject | `studytime` | `failures` | `G1 / G2` | Predicted Final Score (`G3 / 20`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **High-Achieving Student** | Math | 4 (`>10h`) | 0 | `17 / 18` | **18.18 / 20** |
| **Average Student** | Portuguese | 2 (`2–5h`) | 0 | `12 / 12` | **12.33 / 20** |
| **At-Risk Student** | Math | 1 (`<2h`) | 2 | `6 / 5` | **4.22 / 20** |

Unseen Test Set comparisons confirmed crisp accuracy — e.g., Test Student #4: Actual **11** vs Predicted **11.13** (difference `-0.13`), Student #2: Actual **8** vs Predicted **7.76** (difference `+0.24`), and Student #5: Actual **12** vs Predicted **12.37** (difference `-0.37`).

---

# Chapter 4: Task 3 — Market Basket Analysis (Association Rules)

**Notebook:** `market_basket_analysis.ipynb` | **Dataset:** `Online Retail.xlsx` (UCI)

## 4.1 Theoretical Background & Apriori Algorithm (Association Rules Lab)
**Association Rule Learning** is an unsupervised rule-based technique that discovers co-occurrence patterns in transactional datasets (e.g., Shopping Cart Analysis, Movie Recommendations) in the form:
$$\text{If } A \text{ (Antecedent / LHS)} \longrightarrow \text{Then } B \text{ (Consequent / RHS)}$$

### Core Evaluation Metrics & Formulas:
1. **Support:** Fraction of all transactions containing itemset $I$ (measures popularity/frequency):
   $$\text{Support}(A \to B) = \frac{\text{\# transactions containing } A \text{ and } B}{\text{Total \# transactions}}$$
2. **Confidence:** Conditional probability that a transaction containing $A$ also contains $B$ (measures rule reliability):
   $$\text{Confidence}(A \to B) = \frac{\text{\# transactions containing } A \text{ and } B}{\text{\# transactions containing } A} = \frac{\text{Support}(A \cup B)}{\text{Support}(A)}$$
3. **Lift:** Measures true association strength over random chance (how many times more likely $B$ is purchased when $A$ is bought):
   $$\text{Lift}(A \to B) = \frac{\text{Confidence}(A \to B)}{\text{Support}(B)} = \frac{\text{Support}(A \cup B)}{\text{Support}(A) \times \text{Support}(B)}$$
   - $\text{Lift} > 1$: Strong positive association (items are bought together more than by chance).
   - $\text{Lift} = 1$: Independent items (co-occurrence is pure coincidence).
   - $\text{Lift} < 1$: Negative association (substitute products).

### Apriori 4-Step Algorithm (from Lab Slides):
1. Set minimum thresholds (`min_support`, `min_confidence` / `min_lift`).
   - *Threshold Heuristic (Lab Slides):* Choose `min_support` based on minimum business frequency — e.g., on a 7,501-basket weekly store dataset, 3 sales/day × 7 days = 21 baskets → `min_support = 21 / 7501 ≈ 0.003` (and actionable retail rules typically target `min_lift >= 3`). On our focused **306 France Train invoices**, `min_support = 0.05` requires at least **16 baskets** (`0.05 × 306`), cleanly filtering out random one-off purchases.
2. Iteratively discover **Frequent Itemsets** exceeding `min_support` ($C_1 \to L_1 \to C_2 \to L_2 \dots$) using the **Apriori Pruning Principle** (any superset of an infrequent itemset cannot be frequent and is pruned immediately).
3. Generate candidate rules from frequent itemsets meeting the threshold.
4. Sort rules by descending **Lift** to prioritize the strongest actionable associations.

#### Worked Example 4 (Association Rules Lab): Apriori Pruning & Rule Metrics on 8 Mini France Baskets
Consider 8 sample baskets from our Online Retail domain containing `Red Clock (R)`, `Green Clock (G)`, `Pink Clock (P)`, and `Gift Bag (B)`:
- `T1: {R, G, P}` • `T2: {R, G}` • `T3: {R, G, P}` • `T4: {R, G}` • `T5: {P, B}` • `T6: {P}` • `T7: {G}` • `T8: {R}`

1. **Apriori Step-by-Step Pruning (`min_support_count = 3`, i.e., `3/8 = 37.5%`):**
   - **Pass 1 ($C_1 \to L_1$):** Counts are `R = 5`, `G = 5`, `P = 4`, `B = 1`. Because `Gift Bag (B)` has count `1 < 3`, it is **pruned immediately** — Apriori skips generating `{R, B}`, `{G, B}`, and `{P, B}` entirely! Surviving $L_1 = \{R, G, P\}$.
   - **Pass 2 ($C_2 \to L_2$):** Pair counts from $L_1$ are `{R, G} = 4`, `{R, P} = 2`, `{G, P} = 2`. Pairs `{R, P}` and `{G, P}` are pruned (`2 < 3`), leaving the single frequent pair $L_2 = \{\{R, G\}\}$.
2. **Evaluating the Rule `Green Clock (G) → Red Clock (R)`:**
   $$\text{Support}(G \to R) = \frac{4}{8} = 0.50 \; (50\%), \qquad \text{Confidence}(G \to R) = \frac{4}{5} = 0.80 \; (80\%)$$
   $$\text{Lift}(G \to R) = \frac{\text{Confidence}(G \to R)}{\text{Support}(R)} = \frac{0.80}{5/8} = \frac{0.80}{0.625} = 1.28$$
   Because $\text{Lift} = 1.28 > 1$, customers buying a Green Clock are **1.28× more likely** to also buy a Red Clock than an average shopper. In our full notebook below, `mlxtend` runs this exact pruning algorithm across **306 France Train invoices × 1,561 products**, discovering rules with Lift up to **13.11**!

> **Why `mlxtend` instead of `apyori` (used in the Lab)?**
> While the lab demonstrated `apyori` on small list-of-lists data requiring manual `RelationRecord` parsing, our project uses **`mlxtend`** with a One-Hot Boolean matrix because it scales faster on large retail datasets and outputs clean Pandas DataFrames ready for visualization, validation, and recommendation queries. (See **Section 6.4** for the exact `apyori` lab syntax if needed for lab quizzes.)

## 4.2 Implementation Walkthrough & Verified Results

### A. Data Quality Audit, Cleaning & France Market Focus (Steps 1, 2 & 3)
- Raw dataset: **541,909 rows × 8 columns**. Six real-world anomalies were detected and eliminated to **0 errors**:
  - `1,454` missing descriptions, `5,268` exact duplicates, `9,288` cancelled invoices (`'C'`), `10,624` rows with `Quantity <= 0`, `2,517` rows with `UnitPrice <= 0`, `113,452` trailing/leading spaces, and `2,760` non-product administrative charges (`POSTAGE`, `Manual`, `Discount`, etc.).
- Result: **522,713 clean transaction lines** (`19,196` invalid rows removed). Note: missing `CustomerID` rows were intentionally retained because Market Basket Analysis operates at the **Invoice (`InvoiceNo`)** level.
- **Why Filter to France?** The UK accounts for ~90% of rows (~18,000 invoices × 4,000 products), creating an enormous sparse matrix. Filtering to **France** yields a homogeneous regional market of **383 invoices × 1,561 unique products** (Median basket size: **17 items**, with **23 large wholesale baskets** exceeding the IQR upper threshold of `51.5`), encoded into a One-Hot Boolean (`True`/`False`) matrix.
- *Note on Scaling & Class Imbalance:* Neither applies here because Market Basket Analysis is unsupervised rule mining on binary presence/absence matrices without continuous feature distances or a supervised class label `y`.

![Dataset Cleaning Impact and France Basket Size Outlier Check](screenshots/mba_01_cleaning_and_basket.png)

### B. Temporal 80/20 Split, Apriori Mining & Supporting Plots (Steps 4 & 5)
- Split France transactions chronologically into **306 Train invoices (80%)** and **77 Test invoices (20%)** to prevent data leakage.
- Ran `apriori(train_basket, min_support=0.05)` and `association_rules(metric='lift', min_threshold=1.0)` on **Train ONLY**, extracting **131 Frequent Itemsets** and **110 Association Rules**.
- **Top Extracted Rules (by Lift):**
  1. `CHILDRENS CUTLERY SPACEBOY` $\longrightarrow$ `CHILDRENS CUTLERY DOLLY GIRL` (**Support = 5.88%**, **Confidence = 90.0%**, **Lift = 13.11**).
  2. `ALARM CLOCK BAKELIKE GREEN + PINK` $\longrightarrow$ `ALARM CLOCK BAKELIKE RED` (**Support = 6.21%**, **Confidence = 86.4%**, **Lift = 9.79**).
  3. `ALARM CLOCK BAKELIKE PINK + RED` $\longrightarrow$ `ALARM CLOCK BAKELIKE GREEN` (**Support = 6.21%**, **Confidence = 90.5%**, **Lift = 9.23**).

![Top 10 Most Purchased Products in France](screenshots/mba_02_top_products.png)

![Association Rules: Support vs Confidence Colored by Lift](screenshots/mba_03_support_vs_confidence.png)

![Top 10 Strongest Association Rules by Lift (Train Set)](screenshots/mba_04_top_rules_lift.png)

### C. Model Validation (`Predicted vs Actual`) & Recommender (Steps 6 & 7)
- **Predicted vs Actual Confidence (Requirement E):** Evaluating the top 6 Train rules on the 77 unseen Test invoices confirmed strong temporal stability:
  - `CUTLERY SPACEBOY → DOLLY GIRL`: Predicted **90.0%** → Actual **100.0%** (`Test Lift = 11.00`).
  - `CLOCK GREEN + PINK → RED`: Predicted **86.4%** → Actual **85.7%** (`Test Lift = 6.60`).
- **Bug-Free Recommendation Engine (`recommend_products` — Requirement D):** Uses exact subset matching (`antecedents.issubset(basket_set)`), excludes items already in the cart, and removes duplicates:
  - **Scenario 1 (Customer bought `'ALARM CLOCK BAKELIKE GREEN'`):** Recommends:
    1. `ALARM CLOCK BAKELIKE RED` (**Confidence = 80.0%**, **Lift = 9.07**)
    2. `ALARM CLOCK BAKELIKE PINK` (**Confidence = 73.3%**, **Lift = 7.48**)
  - **Scenario 2 (Customer basket `['SET/6 RED SPOTTY PAPER CUPS', 'SET/6 RED SPOTTY PAPER PLATES']`):** Recommends:
    1. `SET/20 RED RETROSPOT PAPER NAPKINS` (**Confidence = 76.6%**, **Lift = 6.33**)

![Model Validation: Predicted Confidence (Train) vs Actual Confidence (Test)](screenshots/mba_05_predicted_vs_actual.png)

---

# Chapter 5: Oral Defense Question Bank (32 Expected Questions & Model Answers — 4 Marks)

## Part 1: Preprocessing, Data Leakage & Imbalanced Data (8 Questions)

1. **What is Data Leakage and how did you prevent it across all three tasks?**
   - *Answer:* Data leakage occurs when test-set information influences preprocessing or training, producing inflated scores. We prevented it by splitting data (`80/20`) **first**, computing IQR outlier bounds on `X_train` only, and wrapping `SimpleImputer`, `Scaler`, `OneHotEncoder`, and `SelectKBest` inside a `sklearn Pipeline` so statistics are fitted strictly on training folds.
2. **What is the difference between `fit_transform()` and `transform()`? Why never call `fit_transform()` on `X_test`?**
   - *Answer:* `fit_transform()` learns parameters (mean, median, std, categories) and transforms the data — used on `X_train` only. `transform()` applies those exact training parameters to `X_test`; fitting on `X_test` leaks test distribution statistics and shifts feature scaling inconsistently.
3. **When do we use `Ordinal Encoding` vs `One-Hot Encoding`?**
   - *Answer:* Use `Ordinal Encoding` for ordered categories (e.g., student `studytime: 1..4` or parent education `Medu: 0..4`). Use `One-Hot Encoding` for unordered `Nominal` categories (e.g., chest pain type `cp`, `Mjob`, `subject`) so models do not assume false numerical rankings.
4. **Why do we set `drop='first'` in `OneHotEncoder`?**
   - *Answer:* To avoid the **Dummy Variable Trap** (perfect multicollinearity in linear models), since the dropped category is already implied whenever all remaining dummy columns equal `0`.
5. **Compare `Normalization`, `Standardization`, and `RobustScaler`.**
   - *Answer:* `Normalization` rescales values to $[0, 1]$ and is sensitive to outliers; `Standardization` centers data to mean `0` and std `1` (ideal for near-Gaussian regression features); `RobustScaler` uses Median and IQR, making it resistant to extreme medical outliers.
6. **Do tree-based models like `Random Forest` require feature scaling? Why include them in the same Pipeline?**
   - *Answer:* No — decision trees split on feature thresholds and are scale-invariant. Keeping scaling inside a unified `Pipeline` allows clean, fair benchmarking against scale-sensitive models (`KNN`, `Logistic Regression`) without hurting tree accuracy.
7. **Why is `Accuracy` misleading on imbalanced datasets?**
   - *Answer:* On a 95% negative / 5% positive dataset, always predicting negative yields 95% accuracy while missing 100% of positive cases (`Recall = 0%`). Therefore `Precision`, `Recall`, `F1-Score`, and `ROC-AUC` are essential.
8. **Compare `Undersampling`, `Oversampling`, and `SMOTE`.**
   - *Answer:* `Undersampling` deletes majority rows (loses information); `Oversampling` duplicates minority rows (risks overfitting); `SMOTE` uses KNN to synthesize new minority examples along lines connecting nearby minority points.

## Part 2: Task 1 — Heart Disease Classification (8 Questions)

9. **Why did you convert `num` (0–4) into a binary target (`0` vs `1`)?**
   - *Answer:* The goal is diagnosing Heart Disease presence vs absence (`0 = Healthy`, `1–4 = Diseased`), which enables clear binary metrics (`Recall`, `Precision`, `ROC-AUC`) and directly aligns with medical screening.
10. **Why did you replace `0` values in `chol` and `trestbps` with `NaN`?**
    - *Answer:* A living patient cannot have zero cholesterol or zero blood pressure. Those zeros represent unrecorded missing data; replacing them with `NaN` ensures `SimpleImputer(median)` fills them properly instead of distorting training.
11. **Why use `stratify=y` in `train_test_split` and `StratifiedKFold`?**
    - *Answer:* It preserves the exact class ratio (`55.39%` Diseased vs `44.61%` Healthy) across Train, Test, and every CV fold.
12. **How does `KNN` work and what does `metric='minkowski', p=2` specify?**
    - *Answer:* KNN computes distances from a query point to all training points and predicts the majority class of its $K=5$ closest neighbors. Setting `p=2` in the Minkowski formula corresponds to standard **Euclidean Distance**.
13. **Why did you pass `sparse_output=False` inside `OneHotEncoder`?**
    - *Answer:* `GaussianNB` (Lab 6) requires a dense NumPy array and raises a `TypeError` if passed a sparse matrix.
14. **In Heart Disease diagnosis, which error is more dangerous: `FP` or `FN`, and which metric targets it?**
    - *Answer:* **False Negative (Type II Error)** is far more dangerous because a sick patient is told they are healthy and misses treatment. **`Recall`** ($\frac{TP}{TP+FN}$) targets minimizing FN — our Random Forest achieved **98.97% Recall** (only 9 FN out of 877 diseased patients).
15. **Why did `Random Forest` (99.3%) and `KNN` (99.0%) beat `Logistic Regression` (82.1%) and `Naive Bayes` (81.6%)? Is that overfitting?**
    - *Answer:* It is not overfitting because `5-Fold CV AUC` (`0.9992`) matches Test `ROC-AUC` (`0.9994`). The expanded 8,000-row dataset exhibits tight non-linear local clusters captured well by tree ensembles and KNN, whereas linear/naive models assume linear boundaries or feature independence.
16. **How do brand-new patient inputs undergo the exact same preprocessing as training data?**
    - *Answer:* We clip continuous inputs using the saved training `iqr_bounds` dictionary, then pass them directly into `best_pipeline.predict()`, which automatically applies the fitted `SimpleImputer`, `RobustScaler`, and `OneHotEncoder`.

## Part 3: Task 2 — Student Performance Regression (8 Questions)

17. **Why did you combine `student-mat.csv` and `student-por.csv` with a `subject` column?**
    - *Answer:* Combining both official UCI Student Performance files expands the sample from 395 to **1,044 students**, reducing model variance and enabling the regressor to learn both shared academic/demographic patterns and subject-specific differences (`Math` vs `Portuguese`).
18. **Why keep `SimpleImputer` inside the Pipeline even though the UCI dataset had 0 raw missing values?**
    - *Answer:* It is production best practice — if a brand-new unseen student record arrives with a missing field (e.g., missing `absences` or `Mjob`), the Pipeline imputes it automatically using training medians/modes without crashing.
19. **How does `Linear Regression` compute its coefficients?**
    - *Answer:* Using **Ordinary Least Squares (OLS)**, which selects $\beta_0, \beta_1, \dots, \beta_p$ to minimize the sum of squared residuals $\sum (y_i - \hat{y}_i)^2$.
20. **Why place `SelectKBest(f_regression, k=15)` inside the `Pipeline`?**
    - *Answer:* After one-hot encoding 18 categorical attributes, the feature space expands to over 40 columns. Selecting the top 15 predictors eliminates demographic noise, and placing `SelectKBest` inside the Pipeline guarantees zero validation-fold leakage during `5-Fold CV`.
21. **How did you handle outliers in Student Performance without Data Leakage?**
    - *Answer:* Student `absences` ranged up to `75` days. We computed IQR bounds strictly on `X_train['absences']` (`Upper Bound = 15.0 days`), capped 46 extreme training values, and applied those exact training bounds to `X_test` and new students.
22. **Why did `Lasso Regression` ($R^2 = 0.8121$, `CV R² = 0.8417`) outperform `Random Forest` ($0.7801$) and `Gradient Boosting` ($0.7802$)?**
    - *Answer:* Final grades (`G3`) have a strong linear relationship with prior period grades (`G1`, `G2`) and failures. Lasso's $L_1$ penalty zeroes out weak noisy features, avoiding tree overfitting on 1,044 rows and lowering average error to just **0.90 grade points** (`MAE = 0.90 / 20`).
23. **Explain the difference between `MSE`, `RMSE`, and `R² Score` in this task.**
    - *Answer:* `MSE = 2.9044` is mean squared error (heavily penalizing large misses); `RMSE = 1.7042` is its square root in grade points out of 20; `R² = 0.8121` (`CV R² = 0.8417`) means the model explains over **81%–84%** of variance in final student grades.
24. **Why do a few large negative residuals (`-6` to `-9`) appear in the `Residuals Plot`?**
    - *Answer:* Those points are students whose earlier period grades were passing (`G1, G2 ~ 6–10`), so the model predicted `6–10`, but they did not attend the final exam (`Actual G3 = 0`). All attending students hug the ideal $y = x$ line tightly.

## Part 4: Task 3 — Market Basket Analysis (8 Questions)

25. **Why were `Feature Scaling` and `Class Imbalance` not applied in Market Basket Analysis?**
    - *Answer:* Association rule mining is unsupervised learning on binary presence/absence (`True`/`False`) transaction matrices — there is no continuous distance calculation and no supervised target variable `y`.
26. **Why did you delete invoices starting with `'C'` and items like `'POSTAGE'`?**
    - *Answer:* `'C'` invoices are cancellations/returns rather than purchases, and `'POSTAGE'` is a shipping fee appearing on most invoices that creates useless rules like `(Any Product → POSTAGE)`.
27. **Why did you keep rows with missing `CustomerID` (~135,000 rows)?**
    - *Answer:* Market Basket Analysis groups items by **`InvoiceNo`** (shopping cart), not by customer account. Dropping missing `CustomerID`s would unnecessarily discard 25% of valid sales baskets.
28. **Why filter the analysis to `France` instead of running Apriori on all countries?**
    - *Answer:* UK represents ~90% of rows (~18k invoices × 4k items), causing sparse memory bloat and mixing regional shopping habits. France provides 383 clean, homogeneous transactions ideal for Apriori at `min_support = 0.05`.
29. **Define `Support`, `Confidence`, and `Lift`. Why is high `Confidence` alone not enough?**
    - *Answer:* `Support` measures itemset frequency; `Confidence` measures $P(B \mid A)$; `Lift` measures how much stronger the rule is than random chance. High `Confidence` can be misleading if item $B$ is already bought in 90% of all baskets (`Lift ≈ 1`, no real association).
30. **How do you interpret `Lift = 13.11` for `CUTLERY SPACEBOY → CUTLERY DOLLY GIRL`?**
    - *Answer:* Customers buying `CUTLERY SPACEBOY` are **13.11 times more likely** to also buy `CUTLERY DOLLY GIRL` compared to an average shopper — a prime opportunity for product bundling and shelf co-placement.
31. **How did you implement `Predicted vs Actual` validation for an unsupervised Apriori model?**
    - *Answer:* We split France invoices temporally 80% Train / 20% Test, mined rules strictly on Train (`Predicted Confidence`), and measured how often those exact rules held true on the 77 unseen Test invoices (`Actual Confidence`), observing strong agreement (e.g., `90.0%` predicted vs `100.0%` actual).
32. **Why does `recommend_products()` check `antecedents.issubset(basket_set)`?**
    - *Answer:* Checking `item in antecedents` mistakenly triggers multi-item rules (e.g., `{GREEN, PINK} → {RED}`) even when the customer only bought `GREEN`, producing inaccurate duplicate suggestions. Using `issubset()` guarantees all rule preconditions are met and supports both single-item and multi-item baskets cleanly.

---

# Chapter 6: Quick Oral Defense Cheat Sheet & Pre-Discussion Revision Guide

> Use this final 1-page reference right before entering the oral defense to review all key numbers, formulas, and a smooth 2-minute walkthrough script.

## 6.1 Smooth 2-Minute Project Walkthrough Pitch
1. **Opening (15s):** "Our Data Mining project implements our three assigned tasks (**2 - 3 - 1**): Heart Disease Classification, Student Performance Regression, and Market Basket Analysis — all built inside leak-free scikit-learn Pipelines with 80/20 splits and 5-Fold Cross-Validation."
2. **Task 1 — Heart Disease Classification (30s):** "We cleaned 8,000 clinical records down to 7,915, replaced impossible zero cholesterol/blood pressure values with `NaN`, capped outliers via Train-only IQR, used `RobustScaler` + `OneHotEncoder`, checked mild class imbalance (`1.24:1`, handled via `class_weight='balanced'`), and compared 5 models including Lab 6's `KNN` and `Gaussian Naive Bayes`. **Random Forest** achieved **99.31% accuracy**, **98.97% Recall** (only 9 FN), and **0.9994 ROC-AUC** (`5-Fold CV = 0.9992`)."
3. **Task 2 — Student Performance Regression (30s):** "We combined both official UCI files (`student-mat.csv` + `student-por.csv` = **1,044 students**), capped 46 extreme `absences` values (>15 days) strictly on Train, and wrapped `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and `SelectKBest(k=15)` in a leak-free Pipeline. **Lasso Regression** ranked first with **`R² = 0.8121`**, **`5-Fold CV R² = 0.8417`**, `RMSE = 1.70`, and **`MAE = 0.90` points out of 20**."
4. **Task 3 — Market Basket Analysis (30s):** "From 541,909 UCI Online Retail rows, we removed 19,196 invalid rows (cancellations `'C'`, non-positive prices/quantities, duplicates, and `POSTAGE`), focused on France's 383 clean invoices, and split temporally 80/20. Running `mlxtend` Apriori on Train (`min_support=0.05`) yielded **110 rules** with Lift up to **13.11**, validated on unseen Test invoices (`90%` predicted vs `100%` actual confidence), powering our exact-subset recommendation function."

## 6.2 Master Numbers Quick-Reference Table

| Metric / Fact | Task 1: Classification (#2) | Task 2: Regression (#3) | Task 3: Association Rules (#1) |
| :--- | :--- | :--- | :--- |
| **Dataset & Clean Size** | `heart_disease_class.csv` (`7,915 × 15`) | `student-mat/por.csv` (`1,044 × 34`) | `Online Retail.xlsx` → France (`383 × 1,561`) |
| **Target / Output** | Binary `num > 0` (`55.4%` vs `44.6%`) | Final Score `G3` (`0–20`, Mean `11.34`) | Frequent Itemsets (`131`) & Rules (`110`) |
| **Train / Test Split** | `6,332` / `1,583` (`80/20` Stratified) | `835` / `209` (`80/20`) | `306` / `77` (`80/20` Temporal) |
| **Outlier Handling** | IQR Capping on 5 numeric cols (Train) | IQR Capping on `absences` (`15.0d`, 46 capped) | Basket Size IQR Check (`51.5` items, 23 large) |
| **Winning Model** | **Random Forest** (2nd: `KNN 98.99%`) | **Lasso Regression** (2nd: `Linear 0.8072`) | **Apriori (`mlxtend`)** (`min_support = 0.05`) |
| **Headline Metrics** | `Acc 99.31%` • `F1 0.9937` • `AUC 0.9994` | `R² 0.8121` • `CV 0.8417` • `RMSE 1.70` • `MAE 0.90` | `Max Lift 13.11` • `Pred 90% → Act 100%` |
| **New Values Test** | High-Risk: `99.5%` \| Healthy: `0.0%` | High: `18.18` \| Avg: `12.33` \| Risk: `4.22` | `GREEN` → `RED (80%)`, `PINK (73.3%)` |

## 6.3 Master Formulas Quick-Reference Card

| Concept | Formula |
| :--- | :--- |
| **Min-Max Normalization** | $X_{\text{new}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}}$ |
| **Z-Score Standardization** | $X' = \frac{X - \mu}{\sigma}$ |
| **Robust Scaling** | $X_{\text{scaled}} = \frac{X - \text{Median}}{\text{IQR}}$ |
| **IQR Outlier Bounds** | $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ |
| **Bayes' Theorem (Naive Bayes)** | $P(c \mid X) \propto P(c) \prod P(x_i \mid c)$ |
| **Accuracy / Precision / Recall** | $\text{Acc}=\frac{TP+TN}{N},\;\; \text{Prec}=\frac{TP}{TP+FP},\;\; \text{Rec}=\frac{TP}{TP+FN}$ |
| **F1-Score** | $F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ |
| **Linear Regression & OLS** | $\hat{y} = \beta_0 + \beta_1 x_1 + \dots + \beta_p x_p,\;\; \min \sum (y_i - \hat{y}_i)^2$ |
| **MSE / RMSE / R²** | $\text{MSE}=\frac{1}{n}\sum(y_i-\hat{y}_i)^2,\;\; \text{RMSE}=\sqrt{\text{MSE}},\;\; R^2=1-\frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$ |
| **Support / Confidence / Lift** | $\text{Sup}(A\cup B),\;\; \text{Conf}=\frac{\text{Sup}(A\cup B)}{\text{Sup}(A)},\;\; \text{Lift}=\frac{\text{Conf}(A\to B)}{\text{Sup}(B)}$ |

## 6.4 Course Lab Python Syntax Quick-Reference (Labs 2–6 & `apyori`)

> **Study Tip:** Our three project notebooks use modern, leak-free **`Pipeline`** and **`mlxtend`** code. The compact reference below summarizes the standalone **Lab Slide Syntax** from `DM_allSections_merged.pdf` so you are 100% covered for both the project oral defense and any practical lab exam without ever needing to reopen the slides.

### Labs 2 & 3 — Data Splitting, Imputation, Encoding & Scaling
```python
# Separate features (X) and target (y) using iloc (Lab 2)
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# Missing values (fit on Train ONLY!), Nominal Encoding & Target Encoding (Lab 2)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
ct = ColumnTransformer([('encoder', OneHotEncoder(), [0])], remainder='passthrough')
X = np.array(ct.fit_transform(X))
X = X[:, 1:]                        # Manual Dummy Variable Trap drop (Labs 2 & 5)
y = LabelEncoder().fit_transform(y) # Encode categorical target Yes/No -> 1/0

# Train/Test Split & Feature Scaling (Lab 3)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_train = sc.fit_transform(X_train) # Learn mean/std on Train ONLY
X_test  = sc.transform(X_test)      # Apply same mean/std to Test
```

### Labs 4, 5 & 6 — Imbalanced Resampling, Linear Regression, KNN & Naive Bayes
```python
# Lab 4: Inspect class balance & Oversample minority class via resample
df['target'].value_counts().plot(kind='bar')
from sklearn.utils import resample
minority_up = resample(minority_df, replace=True, n_samples=len(majority_df), random_state=42)

# Lab 5: Linear Regression parameters (fit_intercept=True, copy_X=True, n_jobs=None, positive=False)
from sklearn.linear_model import LinearRegression
regressor = LinearRegression().fit(X_train, y_train)
plt.scatter(X_train, y_train, color='red'); plt.plot(X_train, regressor.predict(X_train), color='blue')

# Lab 6: KNN (Euclidean via Minkowski p=2), GaussianNB & Confusion Matrix Heatmap
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score
knn = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2).fit(X_train, y_train)
nb  = GaussianNB().fit(X_train, y_train)
sns.heatmap(confusion_matrix(y_test, nb.predict(X_test)), annot=True, fmt='d')
# Note: Lab 6 also visualizes 2D decision boundaries with np.meshgrid() + plt.contourf().
```

### Association Rules Lab — Standalone `apyori` Syntax (vs Our `mlxtend` Notebook)
```python
# Convert transaction DataFrame rows to list-of-lists & mine rules with apyori
from apyori import apriori
transactions = [[str(df.values[i, j]) for j in range(df.shape[1])] for i in range(len(df))]
rules = list(apriori(transactions=transactions, min_support=0.003,
                     min_confidence=0.2, min_lift=3, min_length=2, max_length=2))

# Unpack RelationRecord objects into a clean Pandas DataFrame & inspect Top 10 by Lift
def inspect(results):
    lhs = [tuple(r[2][0][0])[0] for r in results]
    rhs = [tuple(r[2][0][1])[0] for r in results]
    sup = [r[1] for r in results]
    conf = [r[2][0][2] for r in results]
    lift = [r[2][0][3] for r in results]
    return list(zip(lhs, rhs, sup, conf, lift))

rules_df = pd.DataFrame(inspect(rules), columns=['LHS', 'RHS', 'Support', 'Confidence', 'Lift'])
top10 = rules_df.nlargest(n=10, columns='Lift')
```

