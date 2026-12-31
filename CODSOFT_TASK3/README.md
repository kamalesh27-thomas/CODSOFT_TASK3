# Customer Churn Prediction (CodSoft ML Internship, Task 3)

Predicts whether a bank customer is likely to leave.

Dataset: [Bank Customer Churn](https://www.kaggle.com/datasets/shantanudhakadd/bank-customer-churn-prediction), in `data/`.

## Approach
Numbers are scaled and text columns one-hot encoded. Logistic Regression, Random Forest and
Gradient Boosting are compared with 5-fold cross-validation on 80% of the data.
The best model is tested on the other 20%.

## Results (Gradient Boosting, test set)
ROC-AUC 0.87, accuracy 85%, churn precision 0.62, churn recall 0.65.

## Run
```bash
pip install -r requirements.txt
python train.py
python predict.py
```
