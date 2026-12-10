# Forecasting Military Expenditure: ARIMA vs ETS vs GRU

Time series analysis and 5-year forecast of South Africa's annual military expenditure, comparing a classical statistical model (ARIMA), exponential smoothing (ETS) and a small neural network (GRU). 

## Data

[SIPRI Military Expenditure Database](https://www.sipri.org/databases/milex), sheet *Constant (2024) US$*: South Africa, 75 yearly values from 1951 to 2025, in millions of constant 2024 US dollars. Placeholder values (`xxx`, `...`) are treated as missing.

The data file is **not** included here. Download the workbook from SIPRI and place it next to the notebook as `SIPRI-Milex-data-1949-2025_v1.2.xlsx`.

## What the notebook does

1. **Loads and prepares** the series with a yearly date index.
2. **Checks stationarity** with the series, ACF and PACF at the original, first and second difference. One difference is enough (d = 1), the second difference shows signs of over-differencing.
3. **ARIMA.** Orders are chosen by AIC. Both `arma_order_select_ic` and `auto_arima` (KPSS test, exhaustive search) select ARIMA(0,1,2). Residual diagnostics are included.
4. **ETS.** Six exponential smoothing models (additive/multiplicative error × no/additive/damped trend) are compared by AIC, and the best one is analysed.
5. **GRU.** A small recurrent network (16 hidden units) predicts the next year from the previous five, and the forecast is built recursively.
6. **Compares** the three forecasts for 2026–2030.

## Results

| Model | Specification | Key diagnostics | Forecast 2026 → 2030 |
|---|---|---|---|
| ARIMA | (0,1,2), no drift | AIC 1022.2; MA coefficients 0.70 and 0.30 (both significant); Ljung-Box p = 0.88 | ≈ 3,050, flat, with a wide 95% interval (≈ 1,300–4,900 by 2030) |
| ETS | A,Ad,N (additive error, damped trend) | AIC 1045.8; smoothing parameters at the upper bound, damping 0.55; Ljung-Box p = 0.24 | ≈ 2,980 → 2,950, flat to slightly down |
| GRU | 16 units, window of 5 years, 300 epochs | residuals without significant autocorrelation | ≈ 3,070 → 3,580, steady rise |

- The two statistical models agree: after a decline in recent years they mostly repeat the last value, and their one-step fits visibly trail the data, as for a random-walk-like series.
- The GRU is the only model that predicts a recovery.
- With no ground truth for 2026–2030 and no backtest, the notebook cannot say which forecast is better (see below).

## Limitations

- **No accuracy comparison.** The forecasts are compared visually. The GRU has the last 6 years set aside as a test part, but they are not scored, and ARIMA and ETS are fitted on the full series.
- **AIC only within a family.** AIC values of ARIMA and ETS are not strictly comparable, and the GRU has no likelihood at all.
- **ETS parameters hit their bounds.** The smoothing parameters of the chosen ETS model are at the upper limit, so the fit is close to "last value plus a fading trend".
- **Small data for a neural network.** 75 yearly points are very little for a GRU, and its training loss is not logged.
- **One series, no seasonality.** Only one country and yearly data are used.

Natural next step: a rolling-origin backtest that reports MAE/RMSE on held-out years for all three models.

## Getting started

```bash
pip install pandas numpy scipy matplotlib statsmodels pmdarima openpyxl torch jupyter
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

Python, pandas, statsmodels, pmdarima, PyTorch, SciPy, Matplotlib.
