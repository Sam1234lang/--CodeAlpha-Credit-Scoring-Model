# CodeAlpha – Credit Scoring Model (Task 1)

## Project objective
Build a machine-learning classification model that predicts a creditworthiness label from applicant financial/profile features.

## Important dataset note
`credit_data.csv` is a **synthetic practice dataset generated for learning**. It is not real customer data, not sourced from a credit bureau, and not suitable for real lending decisions. The `creditworthy` column is a generated target label.

## Features
- age
- annual_income
- loan_amount
- credit_score
- existing_debt
- employment_years

Target: `creditworthy` (1 = positive class, 0 = negative class).

## Project files
- `credit_data.csv` – sample synthetic dataset
- `train.py` – preprocessing, training, evaluation and model saving
- `app.py` – optional Streamlit prediction demo
- `requirements.txt` – Python dependencies

## Run locally (Windows)
1. Install Python 3.10 or newer.
2. Open Command Prompt in this project folder.
3. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
4. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Train the model:
   ```bash
   python train.py
   ```
6. Run the optional demo:
   ```bash
   streamlit run app.py
   ```

Training creates `credit_scoring_model.joblib` and `evaluation_metrics.json`.

## Methodology
1. Load the CSV with pandas.
2. Separate features and target.
3. Split data into training and test sets (80/20, stratified).
4. Impute missing numeric values with the median.
5. Standardize numeric features.
6. Train Logistic Regression with balanced class weights.
7. Evaluate using accuracy, precision, recall, F1-score, ROC-AUC and confusion matrix.

## Before internship submission
- Understand and be able to explain each code section.
- Verify results by running the project yourself.
- Add your own observations, screenshots and improvements.
- Replace the practice dataset with a properly licensed, documented dataset if your mentor requires a real dataset.
- Do not claim this synthetic dataset represents real applicants.
- Upload the complete source code to a GitHub repository named `CodeAlpha_CreditScoringModel` (or the exact naming convention specified by your coordinator).
- Record your own project explanation video and submit through the official form.

## Limitations
This model is for education only. Credit decisions are high-impact decisions and require representative, lawful data, fairness testing, explainability, security and human review. This demo must not be used to approve or reject actual loan applicants.
