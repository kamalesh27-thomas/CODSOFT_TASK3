"""Enter a customer's details to predict churn. Press Enter to use the value in brackets."""
import joblib
import pandas as pd

saved = joblib.load("results/churn_model.joblib")


def ask(label, default, kind=str, allowed=None):
    while True:
        text = input(f"{label} [{default}]: ").strip() or str(default)
        try:
            value = kind(text.capitalize() if kind is str else text)
        except ValueError:
            print("Please enter a number.")
            continue
        if allowed is None or value in allowed:
            return value
        print("Choose one of:", allowed)


customer = {
    "Geography": ask("Country", "France", allowed=["France", "Germany", "Spain"]),
    "Gender": ask("Gender", "Female", allowed=["Female", "Male"]),
    "CreditScore": ask("Credit score", 650, int),
    "Age": ask("Age", 40, int),
    "Tenure": ask("Years with the bank", 5, int),
    "Balance": ask("Account balance", 75000, float),
    "NumOfProducts": ask("Number of products (1-4)", 1, int, [1, 2, 3, 4]),
    "HasCrCard": ask("Has credit card (1 yes, 0 no)", 1, int, [0, 1]),
    "IsActiveMember": ask("Active member (1 yes, 0 no)", 1, int, [0, 1]),
    "EstimatedSalary": ask("Estimated salary", 100000, float),
}
prob = saved["model"].predict_proba(pd.DataFrame([customer]))[0, 1]
result = "LIKELY TO LEAVE" if prob >= saved["threshold"] else "LIKELY TO STAY"
print(f"\n{result} (churn score {prob:.0%})")
