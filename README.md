# Customer Churn Prediction (Keras + scikit-learn)

Predicting which telecom customers are about to leave, and why, using the public **IBM Telco Customer Churn** dataset (7,043 customers, 21 attributes).

The final model catches **~78 % of churning customers** (ROC-AUC 0.84) and identifies the four business levers most strongly linked to churn.

![Churn drivers](images/churn_drivers.png)

## Results

Evaluated on a held-out test set of 1,409 customers:

| Model | Accuracy | Recall (churners caught) | F1 | ROC-AUC |
|---|---|---|---|---|
| Baseline: always predict "No churn" | 73.5 % | 0 % | 0.00 | 0.50 |
| Course version: 3 features, no class weights | 79.4 % | 46 % | 0.54 | n/a |
| Logistic Regression | 74.0 % | **78.3 %** | 0.62 | **0.842** |
| Random Forest | **75.3 %** | 77.3 % | **0.62** | **0.842** |
| Neural Network (Keras) | 75.2 % | 77.5 % | **0.62** | 0.838 |

![ROC curves and confusion matrix](images/roc_and_confusion.png)

### Key takeaways
- **Accuracy is misleading on this data.** 73.5 % of customers stay, so a model that never predicts churn already scores 73.5 %. The models are compared on recall, F1 and ROC-AUC instead.
- **Using all features plus class weights raised recall from 46 % to ~78 %.** Accuracy drops slightly because the model accepts more false alarms in return for missing far fewer churners. For retention, that is the right trade-off.
- **The neural network performs on par with logistic regression and random forest.** On a small tabular dataset, the simpler model is just as accurate and easier to explain.

## What drives churn?

| Factor | Churn rate | Suggested action |
|---|---|---|
| Month-to-month contract | 42.7 % (vs 2.8 % on two-year) | Offer discounts for annual contracts |
| First 6 months of tenure | 52.9 % (vs 9.5 % after 4 years) | Strengthen onboarding and early check-ins |
| Pays by electronic check | 45.3 % (vs 15–17 % on auto-pay) | Encourage automatic payment |
| No tech support | 41.6 % (vs 15.2 % with it) | Bundle tech support, especially with fiber |

![Feature importance](images/feature_importance.png)

## Approach

1. **Cleaning.** `TotalCharges` is stored as text and is blank for 11 brand-new customers. It is converted to a number, with the blanks filled as 0.
2. **Feature engineering.** The 16 categorical columns are one-hot encoded, giving 30 features in total, and numeric features are standardised.
3. **Split.** 60 % train, 20 % validation (used for early stopping) and 20 % test, all stratified on churn.
4. **Class imbalance.** Balanced class weights are used for every model.
5. **Neural network.** Dense(64) → Dropout(0.3) → Dense(32) → Dropout(0.2) → sigmoid output, with L2 regularisation, the Adam optimiser and early stopping on validation AUC.

![Training curves](images/nn_training_curves.png)

## Repository structure

```
├── data/customer_churn.csv                  # IBM Telco Customer Churn dataset
├── notebooks/
│   ├── 01_course_project_keras.ipynb        # Original course project (3 simple Keras models)
│   └── 02_extended_churn_model.ipynb        # Full pipeline: all features, baselines, class weights
├── images/                                  # Charts used in this README
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/pankajkhoche/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
jupyter notebook notebooks/02_extended_churn_model.ipynb
```

Tested with Python 3.11 and TensorFlow 2.22.

## Background

This started as a project in an AI certification course. The course brief covered data manipulation, visualisation and three small Keras models (notebook 01). Notebook 02 extends that work with the full feature set, class-imbalance handling, baseline comparisons and business insights.
