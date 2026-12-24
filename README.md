# House Price Prediction System

An end-to-end machine learning project that predicts house sale prices with Linear Regression, with a Streamlit web app.

![App screenshot](screenshots/app.png)

## Results (test data)
| Metric | Value |
|---|---|
| R² score | 0.918 |
| Mean absolute error | $16,607 |
| Root mean squared error | $24,138 |

Always guessing the average price would give an error of $60,344.

## Charts
![Important features](important_features.png)
![Actual vs predicted](actual_vs_predicted.png)

## Run the app
    pip install -r requirements.txt
    streamlit run app.py

The saved model needs the scikit-learn version listed in `requirements.txt` (Python 3.11 or later).

## Files
- `house_price_prediction.ipynb`: cleaning, exploration, training, evaluation and saving the model
- `app.py`: prediction interface with a likely price range and neighborhood comparison
- `house_price_model.joblib`: trained model

## Data and limitations
Ames Housing data, compiled by Dean De Cock, via [this repository](https://github.com/wblakecannon/ames). Prices are in US dollars for Ames, Iowa, 2006 to 2010, so they do not apply to other places or current markets.
