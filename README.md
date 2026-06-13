
# Lyon Rent Price Prediction

A data science portfolio project that predicts apartment rent in Lyon using listing characteristics such as surface area, arrondissement, furnished status, charges, and transport proximity.

## Why this project exists
Housing search is a real problem in Lyon. This project turns that practical problem into a clean machine-learning workflow: data preparation, baseline model, model comparison, evaluation, and a simple app.

## Dataset
The included dataset is synthetic but realistic and stored in:
```text
data/raw/lyon_rent_sample.csv
```

It can later be replaced with real collected rental listings.

## ML workflow
- Load listing data
- Encode categorical variables
- Scale numeric variables
- Compare Linear Regression and Random Forest
- Save the best model
- Document model limitations

## How to run
```bash
pip install -r requirements.txt
python src/train_model.py
```

To launch the app:
```bash
streamlit run app/streamlit_app.py
```

## What this demonstrates
- Regression modeling
- Baseline comparison
- Feature preprocessing
- Model evaluation
- Model-card documentation
- Streamlit app deployment readiness

## Important limitation
This is a portfolio project using synthetic data. It should not be used for actual rent decisions without replacing the sample with verified real-world data.
