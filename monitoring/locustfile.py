"""Locust load test for the RiskScope Credit Risk API (SEAES-CS2627, Milestone 6).

Run interactively:
    uv run locust -f monitoring/locustfile.py --host http://127.0.0.1:8000
    (then open http://localhost:8089)

Run headless baseline:
    uv run locust -f monitoring/locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 10 -r 2 -t 20s
"""

import random

from locust import HttpUser, between, task

LOW_RISK_APPLICATION = {
    "Age": 42,
    "AppliedAmount": 2000,
    "Amount": 2000,
    "Interest": 10.0,
    "LoanDuration": 24,
    "MonthlyPayment": 92.0,
    "IncomeTotal": 3800,
    "ExistingLiabilities": 1,
    "LiabilitiesTotal": 250,
    "RefinanceLiabilities": 0,
    "DebtToIncome": 8.0,
    "FreeCash": 2100.0,
    "NoOfPreviousLoansBeforeLoan": 2,
    "AmountOfPreviousLoansBeforeLoan": 4000,
    "PreviousRepaymentsBeforeLoan": 4000,
    "PreviousEarlyRepaymentsCountBeforeLoan": 1,
    "Country": "EE",
    "Education": 5,
    "EmploymentDurationCurrentEmployer": "MoreThan5Years",
    "OccupationArea": 1,
    "HomeOwnershipType": 1,
    "VerificationType": 4,
    "NewCreditCustomer": False,
}

HIGH_RISK_APPLICATION = {
    "Age": 23,
    "AppliedAmount": 6000,
    "Amount": 6000,
    "Interest": 55.0,
    "LoanDuration": 60,
    "MonthlyPayment": 270.0,
    "IncomeTotal": 900,
    "ExistingLiabilities": 5,
    "LiabilitiesTotal": 650,
    "RefinanceLiabilities": 2,
    "DebtToIncome": 72.0,
    "FreeCash": -50.0,
    "NoOfPreviousLoansBeforeLoan": 0,
    "AmountOfPreviousLoansBeforeLoan": 0,
    "PreviousRepaymentsBeforeLoan": 0,
    "PreviousEarlyRepaymentsCountBeforeLoan": 0,
    "Country": "ES",
    "Education": 2,
    "EmploymentDurationCurrentEmployer": "TrialPeriod",
    "OccupationArea": 10,
    "HomeOwnershipType": 4,
    "VerificationType": 1,
    "NewCreditCustomer": True,
}


class RiskScopeUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task(1)
    def check_health(self) -> None:
        self.client.get("/health", name="/health")

    @task(3)
    def predict_credit_risk(self) -> None:
        payload = random.choice([LOW_RISK_APPLICATION, HIGH_RISK_APPLICATION])
        with self.client.post(
            "/predict",
            json=payload,
            name="/predict",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected status {response.status_code}")
                return
            body = response.json()
            if "default_probability" not in body or "risk_level" not in body:
                response.failure("Missing expected prediction fields")
