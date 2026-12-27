# Stock Price Prediction with LSTM (Netflix)

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Keras](https://img.shields.io/badge/Keras-3-red?logo=keras)
![License](https://img.shields.io/badge/License-MIT-green)

A learning project: one Jupyter notebook that trains three LSTM models on three
years of Netflix (NFLX) daily prices and compares them with simple averaging
baselines.

**The models are not forecasts.** Each one estimates a day's closing price from
that same day's open, high and low, and the high and low are only final once
the day is over. On the same test days, simply repeating the previous day's
close is more accurate than any of the three models (see [Results](#results)).
The [limitations](#limitations) section lists the notebook's other known issues.

**Stack:** Python 3.12 · pandas · NumPy · scikit-learn · statsmodels ·
TensorFlow / Keras 3 · Matplotlib

## Data

`Netflix_Dataset.csv` holds 758 trading days of NFLX prices, from 4 March 2019
to 3 March 2022, downloaded from
[MarketWatch](https://www.marketwatch.com/investing/stock/nflx/download-data).
Its columns are Date (DD-MM-YYYY), Open, High, Low, Close and Volume. It has no
missing values. Volume is not used.

## What the notebook does

1. **Scales** Open, High, Low and Close with `StandardScaler`, fitted on all 758
   rows.
2. **Builds samples.** The input is Open, High and Low over a window of
   `n_steps` days. The target is Close on the **last day of that window**.
3. **Splits by date:** the first 80% of samples for training, the last 20% for
   testing.
4. **Trains three models** with the Adam optimizer, mean-squared-error loss,
   100 epochs and batch size 4:

   | Model | Window | Layers | Parameters |
   | --- | --- | --- | ---: |
   | A | 1 day | LSTM(32, ReLU) → Dense(1) | 4,641 |
   | B | 1 day | 3 × LSTM(50, ReLU) → Dense(1) | 51,251 |
   | C | 10 days | 3 × LSTM(50, ReLU) → Dense(1) | 51,251 |

   Model A holds back the last 20% of its training samples (122) for
   validation. Its validation loss is only printed; nothing uses it. Models B
   and C use no validation set.
5. **Compares** the LSTMs with three averaging baselines.

## Results

These numbers are the outputs saved in the notebook, except the two rules
marked as computed from the CSV. The LSTM results come from a single run with
no fixed random seed, so re-running gives different LSTM values. The baselines
involve no randomness.

### LSTM models

Scores are on the test set: 151 days (28 July 2021 – 2 March 2022) for A and B,
and 149 days (30 July 2021 – 2 March 2022) for C.

| Model | Test RMSE (scaled units) | ≈ Test RMSE in dollars |
| --- | ---: | ---: |
| A | 0.169 | $17.96 |
| B | 0.395 | $41.88 |
| C | 0.209 | $22.14 |

The notebook computes RMSE on the scaled values. The dollar column multiplies
it by 106.07, the standard deviation of Close that `StandardScaler` divided by.
That number comes from the CSV, not from the notebook.

**Two simple rules do better on the same days.** The notebook scores no
baseline on the LSTM test days, so these two are computed from the CSV:

| Rule | Information used | RMSE, A/B test days | RMSE, C test days |
| --- | --- | ---: | ---: |
| Previous day's close | Earlier days only | $14.55 | $14.65 |
| Midpoint of the day's high and low | The same day, like the LSTMs | $5.87 | $5.91 |

All three LSTMs score worse than both rules.

<details>
<summary>Code for these numbers</summary>

```python
import numpy as np, pandas as pd

df = pd.read_csv("Netflix_Dataset.csv")
test = df.iloc[606:757]          # Models A and B; use 608:757 for Model C
rmse = lambda pred: np.sqrt(((test.Close - pred) ** 2).mean())
print(rmse(df.Close.shift(1).iloc[606:757]))   # previous day's close: 14.55
print(rmse((test.High + test.Low) / 2))        # midpoint of the day: 5.87
```

</details>

In this run Model B scores worse on test than Model A. The notebook does not
show why. The two differ in depth, width, training loss (see
[limitations](#limitations)) and training data: Model A's validation split
leaves it 484 of the 606 training samples, while Model B trains on all 606.

The notebook also prints MAPE for each model (0.122, 0.165 and 0.128). Those
are computed on the scaled values, which are centred on zero, so they do not
measure percentage error in the price.

### Averaging baselines

These are computed on the actual prices, in dollars.

| Baseline | What it predicts | Days scored | RMSE | MAPE |
| --- | --- | --- | ---: | ---: |
| Simple moving average | The mean of the last 10 training closes, as one flat line for the whole test period | 151 (29 July 2021 – 3 March 2022) | $100.35 | 16.3% |
| Exponential smoothing (α = 0.1) | Refits on the training data plus its own earlier forecasts, so the forecast stays flat | Same 151 days | $100.24 | 16.3% |
| 2-day average | The mean of the previous two actual closes | 756 (every day from the third onward) | $12.67 | 1.9% |

None of these rows can be compared directly with the LSTM results. The first
two can be compared with each other, but not with the 2-day average:

- The first two baselines forecast the whole test period without seeing any of
  its prices.
- The 2-day average uses only past closes, but it is scored over the whole
  three years.
- The LSTMs see the same day's open, high and low.

### Plots

Both images in `results/` are copies of plots saved in the notebook, and both
are for Model C.

![Model C: predictions vs true values on the 149 test days, in scaled units](results/predicted_vs_actual.png)

*Model C's predictions against the true closing prices on the 149 test days.
The y-axis is in scaled units, not dollars.*

![Model C: training loss over 100 epochs](results/training_loss.png)

*Model C's training loss per epoch. It has no validation curve, because Model C
has no validation set.*

## Limitations

- **The target is the same day's close.** A day's close always lies between
  its low and high, so the inputs bound the answer. A real forecast
  would predict the next day's close from data available before that day.
- **The scaler sees the test data.** `StandardScaler` is fitted on all 758
  rows before the split, so the test period's mean and spread leak into the
  training inputs.
- **Model A has a shape mismatch.**
  - Model A outputs shape `(batch, 1, 1)`, because its LSTM layer uses
    `return_sequences=True`. The targets have shape `(batch,)`.
  - Keras only reconciles shapes whose rank differs by one, so the two arrays
    broadcast against each other. During training, the loss compares each
    prediction with all four targets in its batch.
  - I reproduced this with Keras 3.16. The notebook's saved warning comes from
    line 199 of `keras/src/layers/rnn/rnn.py`, which places its Keras between
    3.10 and 3.15. The shape-matching code is the same in all of those
    releases.
  - Model A's test RMSE is still computed correctly, because the predictions
    are flattened first.
- **The results are from one run.** There is no fixed seed and no repeated
  runs. `Dropout` and `EarlyStopping` are imported but never used.
- **The baselines are not like-for-like.** See [Averaging
  baselines](#averaging-baselines).

## If I revisit this

- Predict the next day's close, using only data from earlier days.
- Fit the scaler on the training rows only.
- Report errors in dollars inside the notebook, next to the two simple rules
  above.
- Fix Model A's output shape, and average results over several seeds.

## Running it

```bash
git clone https://github.com/Paarth01/Stock-Price-Prediction.git
cd Stock-Price-Prediction
python3.12 -m venv venv         # Windows: py -3.12 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate (Git Bash: source venv/Scripts/activate)
pip install pandas numpy matplotlib scikit-learn "statsmodels<0.15" tensorflow notebook
jupyter notebook Stock_Price_Prediction.ipynb
```

The saved outputs were produced with Python 3.12 and Keras 3. The exact package
versions were not recorded.

- statsmodels is pinned below 0.15, because 0.15 raises
  `TypeError: initialization_method must be a string` on the notebook's
  exponential-smoothing call.
- As of December 2026, TensorFlow publishes wheels only for Python 3.10–3.14.

## Files

| File | Contents |
| --- | --- |
| `Stock_Price_Prediction.ipynb` | The notebook, with saved outputs |
| `Netflix_Dataset.csv` | NFLX daily prices, March 2019 – March 2022 |
| `results/` | Two plots copied from the notebook (Model C) |
| `LICENSE` | MIT |

## References

- TensorFlow, [Time series forecasting](https://www.tensorflow.org/tutorials/structured_data/time_series) tutorial
- Keras, [The Sequential model](https://keras.io/guides/sequential_model/) guide
