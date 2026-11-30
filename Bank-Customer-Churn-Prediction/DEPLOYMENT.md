# Streamlit deployment

The app loads the existing model from `models/best_model.pkl`.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## GitHub and Streamlit Community Cloud
Upload `app.py` and this updated `requirements.txt` into the
`Bank-Customer-Churn-Prediction` folder. Keep `models/best_model.pkl`
inside the `models` folder. In Streamlit Community Cloud, select the
repository and use `Bank-Customer-Churn-Prediction/app.py` as the main
file path if deploying from the repository root.

The saved model metadata indicates scikit-learn 1.9.0, so this file pins
that version for pickle compatibility.
