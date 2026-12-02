# Interactive ML Web App (Streamlit)

A web app that serves two scikit-learn models with sliders and instant predictions:

| Tab | Model | Inputs | Output |
|---|---|---|---|
| Titanic survival | Decision Tree classifier | sex, class, age, family aboard, fare, port | Survival probability and verdict |
| California house price | Linear Regression or Decision Tree (switchable) | income, house age, rooms, bedrooms, population, households, location, ocean distance | Predicted price, typical error range, map |

Models are trained in `train_model.py`, saved with **joblib** to `models/`, and loaded by `app.py`.
If a saved model is missing or was made with a different scikit-learn version, the app retrains it automatically from the CSV files in `data/`.

## Model results (held-out test sets)
- Titanic Decision Tree: 78.8% accuracy on 179 unseen passengers (baseline 61.5%). Uses `min_samples_leaf=10` so probabilities are not just 0% or 100%.
- Housing Linear Regression: RMSE about $70,059, R² 0.63.
- Housing Decision Tree (depth 10): RMSE about $61,280, R² 0.71.

## Run locally
```bash
pip install -r requirements.txt
python train_model.py        # optional: re-creates the models/ folder
streamlit run app.py
```

## Deploy free on Streamlit Community Cloud
1. Create a GitHub repository and upload every file in this folder (keep the `data/` and `models/` folders).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repository, branch `main` and main file `app.py`, then **Deploy**.
4. Copy the app link (ending in `.streamlit.app`) and use it as your live demo link.

## Files
```
app.py            Streamlit interface
train_model.py    Trains and saves the models with joblib
requirements.txt  Python packages
data/             titanic.csv, housing.csv
models/           saved .joblib models and metadata.json
```

## Limitations
- Titanic: a small dataset (891 passengers); survival also depended on chance.
- Housing: prices are capped at $500,001 and each row is a whole district from the 1990 census, so predictions are district medians, not single houses. The linear model can give unrealistic values for extreme inputs.
- Educational project, not for real financial or safety decisions.
