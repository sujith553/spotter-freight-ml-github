import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

# Load the known shipment prices and clean invalid weights.
data = pd.read_csv("data/train-test.csv")
data["date"] = pd.to_datetime(data["date"])
data["weight"] = data["weight"].where(data["weight"] > 0)
data["day_of_week"] = data["date"].dt.dayofweek
data["month"] = data["date"].dt.month
data["day_of_month"] = data["date"].dt.day

# Train on earlier shipments and test on later ones.
train = data[data["date"] < "2025-08-31"]
test = data[data["date"] >= "2025-08-31"]
actual = test["posted_rate"]

rate_per_mile = (train["posted_rate"] / train["distance"]).median()
baseline = test["distance"] * rate_per_mile

categories = ["pickup", "delivery", "equipment"]
numbers = ["distance", "weight", "day_of_week", "month", "day_of_month"]
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=float("nan"))
prepare = ColumnTransformer([
    ("categories", encoder, categories),
    ("numbers", "passthrough", numbers),
])
model = make_pipeline(prepare, HistGradientBoostingRegressor(
    categorical_features=[0, 1, 2], loss="absolute_error",
    max_iter=160, random_state=42,
))
model.fit(train[categories + numbers], train["posted_rate"])
predictions = model.predict(test[categories + numbers])

print(f"Train: {len(train):,} | Test: {len(test):,}")
print(f"Baseline average error: ${mean_absolute_error(actual, baseline):.2f}")
print(f"Model average error: ${mean_absolute_error(actual, predictions):.2f}")



# Retrain using all 48,000 labeled shipments before exporting predictions.
model.fit(data[categories + numbers], data["posted_rate"])


def predict_rates(rows):
    features = rows.copy()
    dates = pd.to_datetime(features["date"])
    features["weight"] = features["weight"].where(features["weight"] > 0)
    features["day_of_week"] = dates.dt.day_of_week
    features["month"] = dates.dt.month
    features["day_of_month"] = dates.dt.day
    return model.predict(features[categories + numbers]).round(2)


validation = pd.read_csv("data/validation.csv")
template = pd.read_csv("data/validation-predictions-template.csv")
rates_by_id = pd.Series(predict_rates(validation), index=validation["load_id"])
template["predicted_rate"] = template["load_id"].map(rates_by_id)
if len(template) != 12000 or template["predicted_rate"].isna().any():
    raise ValueError("Expected a prediction for each of the 12,000 loads.")
template.to_csv("validation_predictions.csv", index=False)

december = pd.read_csv("data/december-chart-inputs.csv")
december["predicted_rate"] = predict_rates(december)
december.to_csv("december_predictions.csv", index=False)
print(f"Saved {len(template):,} validation predictions and {len(december)} December predictions.")