# Online Shopper Purchase Prediction - ML Assignment 2

## a. Problem Statement

The objective of this project is to predict whether an online shopping visitor will complete a **purchase (generate revenue)** or **leave without purchasing** based on their browsing session attributes. This is formulated as a **binary classification** problem.

We implement **six different machine learning classification models** on the same dataset, evaluate each using six standard metrics, compare their performance, and deploy the best results through an interactive **Streamlit web application**.

The dataset comes from the UCI Machine Learning Repository and captures real browsing session data from an online store, including page visit durations, bounce rates, exit rates, page values, special days, visitor type, and more — providing 17 input features and over 12,300 instances with a naturally imbalanced target (only ~15.5% of sessions lead to a purchase).

---

## b. Dataset Description

| Property | Details |
|----------|---------|
| **Dataset Name** | UCI Online Shoppers Purchasing Intention Dataset |
| **Source** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/468/online-shoppers-purchasing-intention-dataset) |
| **Original Authors** | C. Okan Sakar, S. Olcay Polat, M. Katircioglu, Y. Kastro (2018) |
| **Total Instances** | 12,330 |
| **Number of Features** | 17 |
| **Target Variable** | Binary: Purchase (Revenue=True) = 1, No Purchase (Revenue=False) = 0 |
| **Class Distribution** | No Purchase: 10,422 (84.5%) / Purchase: 1,908 (15.5%) |
| **Train/Test Split** | 80% training / 20% testing (stratified) |
| **Preprocessing** | Categorical encoding (Month ordinal, VisitorType label), StandardScaler on all features |

### Feature Details

| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | Administrative | Integer | Number of administrative pages visited |
| 2 | Administrative_Duration | Continuous | Total time spent on administrative pages (seconds) |
| 3 | Informational | Integer | Number of informational pages visited |
| 4 | Informational_Duration | Continuous | Total time spent on informational pages (seconds) |
| 5 | ProductRelated | Integer | Number of product-related pages visited |
| 6 | ProductRelated_Duration | Continuous | Total time spent on product-related pages (seconds) |
| 7 | BounceRates | Continuous | Average bounce rate of pages visited by the visitor |
| 8 | ExitRates | Continuous | Average exit rate of pages visited by the visitor |
| 9 | PageValues | Continuous | Average page value of pages visited (from Google Analytics) |
| 10 | SpecialDay | Continuous | Closeness of browsing date to a special day (e.g., Valentine's Day) |
| 11 | Month | Ordinal | Month of the year the session occurred (encoded 1-12) |
| 12 | OperatingSystems | Integer | Operating system of the visitor |
| 13 | Browser | Integer | Browser used by the visitor |
| 14 | Region | Integer | Geographic region of the visitor |
| 15 | TrafficType | Integer | Traffic source type (e.g., direct, organic search, referral) |
| 16 | VisitorType | Encoded | Type of visitor (Returning, New, Other — label encoded) |
| 17 | Weekend | Binary | Whether the session occurred on a weekend (0 or 1) |

The dataset is **imbalanced** — only ~15.5% of sessions result in a purchase. This makes accuracy alone a poor indicator; hence we use AUC, Precision, Recall, F1, and MCC alongside it.

---

## c. Models Used

Six classification models were trained and evaluated on the **same dataset** with an identical preprocessing pipeline (StandardScaler, 80/20 stratified split, random_state=42).

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8775 | 0.8696 | 0.7247 | 0.3377 | 0.4607 | 0.4393 |
| Decision Tree | 0.8796 | 0.8354 | 0.6375 | 0.5157 | 0.5702 | 0.5049 |
| kNN | 0.8678 | 0.7711 | 0.6284 | 0.3586 | 0.4567 | 0.4076 |
| Naive Bayes | 0.7762 | 0.8036 | 0.3761 | 0.6754 | 0.4831 | 0.3795 |
| Random Forest (Ensemble) | 0.9019 | 0.9160 | 0.7303 | 0.5812 | 0.6472 | 0.5963 |
| XGBoost (Ensemble) | **0.9047** | **0.9300** | **0.7304** | **0.6099** | **0.6648** | **0.6131** |

**Best overall model: XGBoost** — highest on all 6 metrics.

### Observations on Model Performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Achieves 87.75% accuracy, but this is largely driven by correctly predicting the majority class (no purchase). The recall of only 33.77% means the model misses approximately two-thirds of actual purchasers. The linear decision boundary is insufficient for capturing the complex, non-linear interactions between browsing patterns (page visits, durations, bounce rates) and purchasing behavior. Despite decent precision (72.47%), the low recall makes it unsuitable as a standalone purchase predictor. The MCC of 0.4393 confirms moderate but imbalanced predictive capability. |
| Decision Tree | Provides a better balance between precision (63.75%) and recall (51.57%) compared to the linear models. The F1 score of 0.5702 shows meaningful improvement in minority class detection. However, the AUC of 0.8354 is below most other models, indicating poor probability calibration — the tree makes hard boundary splits without nuanced confidence scoring. The max_depth=10 constraint helps prevent overfitting on the highly variable browsing duration features, but limits the tree's ability to capture subtle purchase signals. |
| K-Nearest Neighbors | With k=5 and uniform weights, the distance-based classifier achieves 86.78% accuracy but struggles significantly with the minority class (recall 35.86%). KNN is particularly challenged by this dataset because browsing sessions are high-dimensional (17 features) and the curse of dimensionality weakens distance-based similarity. StandardScaler normalization helps, but neighbors of potential purchasers are still dominated by the much larger non-purchase class. The AUC of 0.7711 (lowest among all models) reflects poor ranking quality. |
| Naive Bayes | Records the lowest accuracy (77.62%) and precision (37.61%), generating the most false positives among all models. However, it achieves the highest recall (67.54%) — capturing more actual purchasers than any other model. The Gaussian independence assumption is heavily violated in this dataset (e.g., ProductRelated and ProductRelated_Duration are strongly correlated, as are BounceRates and ExitRates). This leads to overconfident probability estimates that flag many non-purchasers as buyers. The MCC of 0.3795 is the lowest overall, confirming weak discriminative power. |
| Random Forest (Ensemble) | Second-best model overall with strong performance across all metrics (accuracy 90.19%, AUC 0.9160). The bagging ensemble of 100 decision trees reduces variance through bootstrap aggregation, making it robust to the noisy duration and rate features in the browsing data. Its precision (73.03%) and recall (58.12%) strike a good balance. The high AUC indicates excellent probability calibration — it ranks potential purchasers reliably. However, XGBoost edges it out slightly on every metric, likely because gradient boosting's sequential error correction better addresses the class imbalance. |
| XGBoost (Ensemble) | **Best model overall.** Achieves the highest scores on all 6 metrics: accuracy (90.47%), AUC (0.9300), precision (73.04%), recall (60.99%), F1 (0.6648), and MCC (0.6131). Gradient boosting sequentially builds trees that focus on previously misclassified samples, which is particularly effective for the minority purchase class in this imbalanced dataset. The learning_rate=0.1 with 100 estimators and max_depth=6 provides an optimal complexity-regularization balance. The AUC of 0.9300 demonstrates excellent discriminative ability — the model reliably distinguishes browsers from buyers across various decision thresholds. |

---

## Project Structure

```
ml_assignment_2/
│── app.py                          # Streamlit web application
│── requirements.txt                # Python dependencies
│── README.md                       # This documentation file
│── model/
│   ├── train_models.py             # Model training and evaluation script (.py)
│   ├── test_data.csv               # Sample test data for the Streamlit app
│   ├── online_shoppers.csv         # UCI Online Shoppers dataset
│   ├── logistic_regression.pkl     # Trained Logistic Regression model
│   ├── decision_tree.pkl           # Trained Decision Tree model
│   ├── k-nearest_neighbors.pkl     # Trained KNN model
│   ├── naive_bayes_gaussian.pkl    # Trained Naive Bayes model
│   ├── random_forest.pkl           # Trained Random Forest model
│   ├── xgboost.pkl                 # Trained XGBoost model
│   ├── scaler.pkl                  # Fitted StandardScaler
│   ├── results.json                # Pre-computed evaluation results
│   ├── feature_names.json          # Feature column names
│   └── dataset_info.json           # Dataset metadata
```

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ml_assignment_2
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Retrain all models:**
   ```bash
   python model/train_models.py
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## Streamlit App Features

| Feature | Description |
|---------|-------------|
| **Dataset Upload (CSV)** | Upload test data CSV; the app validates columns and runs predictions |
| **Model Selection Dropdown** | Choose any of the 6 trained models from the sidebar |
| **Evaluation Metrics Display** | View Accuracy, AUC, Precision, Recall, F1, MCC for each model |
| **Confusion Matrix** | Visual heatmap of true vs predicted labels |
| **Classification Report** | Detailed per-class precision, recall, F1, and support |
| **Model Comparison** | Side-by-side bar chart comparing all 6 models across all metrics |
| **Predictions Download** | Export predictions as CSV after upload |

---

## Technologies Used

- **Python 3.x**
- **Scikit-learn** — Logistic Regression, Decision Tree, KNN, Gaussian Naive Bayes, Random Forest
- **XGBoost** — Gradient Boosted Trees
- **Streamlit** — Interactive Web Application Framework
- **Pandas & NumPy** — Data Processing
- **Matplotlib & Seaborn** — Data Visualization

---

## Live App

[Streamlit App Link] *(to be updated after deployment on Streamlit Community Cloud)*
