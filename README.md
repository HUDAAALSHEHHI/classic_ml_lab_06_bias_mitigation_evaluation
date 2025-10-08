# Bias Mitigation and Model Evaluation

This experiment demonstrates the effect of mitigating **data imbalance** on model performance and fairness.  
We compare a Logistic Regression model trained on the original imbalanced dataset with one trained on data rebalanced using **SMOTE**.

## Notebook
[`classic_ml_lab_06_bias_mitigation_evaluation.ipynb`](classic_ml_lab_06_bias_mitigation_evaluation.ipynb)

## Objective
- Show how **imbalanced data** can lead to biased predictions.
- Demonstrate how **SMOTE** improves fairness by rebalancing minority classes.
- Highlight the importance of using **balanced metrics** such as *Balanced Accuracy* and *Class-wise Precision/Recall*.

## Usage
1. Open the notebook in **Google Colab** or a local Jupyter environment.
2. Run each cell in order to:
   - Generate synthetic imbalanced data.
   - Train the baseline model.
   - Apply SMOTE to rebalance the dataset.
   - Retrain and compare performance using fairness metrics and confusion matrices.

## Dependencies
Install the required libraries:
```bash
pip install imbalanced-learn scikit-learn pandas numpy matplotlib seaborn
