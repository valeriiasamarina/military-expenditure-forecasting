# Forecasting Military Expenditure: ARIMA vs ETS vs GRU

Time series analysis and forecasting of South Africa's annual military expenditure. A classical statistical model (ARIMA), exponential smoothing (ETS) and a small neural network (GRU) are fitted on 1951–2015, compared on a 10-year holdout (2016–2025) and used to forecast 2026–2030. Originally written as a course project (NI-SCR, FIT ČVUT).

## Data

[SIPRI Military Expenditure Database](https://www.sipri.org/databases/milex), sheet *Constant (2024) US$*: South Africa, 75 yearly values from 1951 to 2025, in millions of constant 2024 US dollars. Placeholder values (`xxx`, `...`) are treated as missing.

The data file is **not** included here. Download the workbook from SIPRI and place it next to the notebook as `SIPRI-Milex-data-1949-2025_v1.2.xlsx`.

## What the notebook does

1. **Loads the data and splits it:** training years 1951–2015 (65 values), test years 2016–2025 (10 values).
2. **Checks stationarity** with the series, ACF and PACF at the original, first and second difference. One difference is enough (d = 1); the second difference shows signs of over-differencing.
3. **ARIMA.** Orders are chosen by AIC. Both `arma_order_select_ic` and `auto_arima` (KPSS test, exhaustive search) select ARIMA(0,1,2). Includes residual diagnostics and test errors.
4. **ETS.** Six exponential smoothing models (additive/multiplicative error × no/additive/damped trend) are compared by AIC, and the best one is analysed.
5. **GRU.** A small recurrent network (16 hidden units, window of 5 years, 260 epochs) predicts the next year, and multi-step forecasts are built recursively.
6. **Compares** the three models by test MAE and RMSE and forecasts 2026–2030 with models refitted on the full series.

## Results

| Model | Specification | Test MAE | Test RMSE | Training diagnostics | Forecast 2026 → 2030 |
|---|---|---|---|---|---|
| ARIMA | (0,1,2), no drift | 436.4 | 493.7 | AIC 889.2; MA coefficients 0.77 and 0.34 (both significant); Ljung-Box p = 0.76 | ≈ 3,050, flat |
| ETS | A,Ad,N (additive error, damped trend) | 433.0 | 492.5 | AIC 913.9; smoothing parameters at the upper bound, damping 0.57; Ljung-Box p = 0.17 | ≈ 2,980 → 2,950, flat |
| GRU | 16 units, window of 5 years | 457.8 | 514.7 | training loss 0.15 → 0.023 (standardised units); residual ACF within the bounds | ≈ 3,050 → 3,480, steady rise |

Units: millions of constant 2024 US dollars; test years 2016–2025.

- **ARIMA and ETS are practically tied** (test error differs by less than 1%), and the GRU is about 5% worse.
- **All three models forecast roughly the last observed value (≈ 3,800)** for 2016–2025, while actual spending fell to ≈ 3,000. A large part of the error is therefore an unforeseeable downturn rather than a model flaw.
- The GRU is the only model that forecasts a recovery for 2026–2030. Given 75 data points and the weakest test score, this should be treated with caution.

## Why are the forecasts almost flat lines?

This is expected and not a bug. The series has no seasonality and no persistent trend and behaves like a random walk. In ARIMA(0,1,2) the moving-average terms influence only the first two forecast steps and the model has no drift. In ETS the trend is damped quickly (damping 0.57). For such a series the best point forecast is "about the last value", and the uncertainty appears as a widening prediction interval instead.

## Limitations

- **No naive baseline.** A "repeat the last value" forecast is not included. Since all three forecasts are close to the last observed value, it should score similarly, so the gain of the models over it is not shown.
- **One test window.** The holdout is a single 10-year period, so differences of a few percent between models are not conclusive. A rolling-origin backtest would be more reliable.
- **AIC only within a family.** AIC values of ARIMA and ETS are not strictly comparable, and the GRU has no likelihood at all.
- **ETS parameters hit their bounds,** so the chosen model is close to "last value plus a fading trend".
- **Small data for a neural network.** 75 yearly points are very little for a GRU.
- **One series, no seasonality.** Only one country and yearly data are used.

## Getting started

```bash
pip install pandas numpy scipy scikit-learn matplotlib statsmodels pmdarima openpyxl torch jupyter
jupyter notebook military-expenditure-forecasting.ipynb
```

The notebook imports `tsplot`, a small helper in this repository (`tsplot.py`) that draws a series together with its ACF and PACF. It was developed with Python 3.12.

## Repository structure

```
military-expenditure-forecasting/
├── README.md
├── military-expenditure-forecasting.ipynb
└── tsplot.py
```

## Tech stack

Python, pandas, statsmodels, pmdarima, PyTorch, scikit-learn (metrics), SciPy, Matplotlib.
