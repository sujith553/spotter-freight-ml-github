# Freight Rate Prediction!!!

This Python project predicts the total posted price of a freight shipment in US dollars. It compares a distance-based baseline with a histogram gradient boosting model.

## Results

I split the 48,000 labeled shipments by date: 38,330 for training before August 31, 2025, and 9,670 for testing from August 31 onward. On that test split, mean absolute error was **$257.17** for the baseline and **$109.05** for the model. These are local results, not Spotter’s hidden-test score.

## Run on Windows

Use Python 3.13. Create a local `data/` folder and place the four CSVs provided with the assessment there: `train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, and `december-chart-inputs.csv`. The original data is not included in this repository.

```cmd
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
```

The script prints the test results, retrains on all labeled rows, and writes `validation_predictions.csv` and `december_predictions.csv`. The assessment’s separate `score.py` checks the CSVs and creates the December chart. I ran it locally and confirmed it accepted 12,000 validation predictions and 31 December predictions.

## AI assistance

I used ChatGPT to help write the training script and troubleshoot Python setup. I ran the model and the assessment checker on my PC and verified the results above.
