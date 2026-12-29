# Metre Price

Estimates the price per square metre in Saudi districts, with a range and a confidence level for every estimate. Trained on 1,436,875 property sales published by the Ministry of Justice on the [Saudi open data platform](https://open.data.gov.sa/ar/datasets/view/7f7def72-977f-4bc2-a7b4-e60e87507252), from 2020 to the third quarter of 2026.

**Live site: https://a5ss.github.io/fair-meter/** (Arabic and English)

[![Home page](docs/home.png)](https://a5ss.github.io/fair-meter/)

## Results

Trained on sales up to the end of 2025, tuned on 2026 Q1, tested on 61,645 sales from 2026 Q2 and Q3. For any quarter the model sees only sales from earlier quarters, because the data is published after a quarter ends.

| Level | R² | Median error | Within 20% |
|---|---|---|---|
| Residential district median, 20 sales or more in the quarter | 0.944 | 9.4% | 72% |
| High-confidence sales (9% of the test) | 0.896 | 9.2% | 79% |
| All single sales | 0.788 | 26.1% | 42% |

![Predicted against paid price](reports/figures/07-predicted-vs-paid.png)

### Comparison

Every method is scored on the same test sales. Lines are 95% confidence intervals, resampled by district.

![Benchmark](reports/figures/02-benchmark.png)

The gap between the final blend and LightGBM alone is small and within the sampling margin. Random forest is slightly ahead on R² and behind on median error.

### Rolling evaluation

Eleven quarters in a row, each predicted by a LightGBM model trained only on what came before it.

![Rolling evaluation](reports/figures/06-rolling-origin.png)

### Reliability

The 80% range held 79.3% of test sales.

![Reliability](reports/figures/09-reliability.png)

### What the model relies on

| | |
|---|---|
| ![Ablation](reports/figures/05-ablation.png) | ![Feature importance](reports/figures/10-importance.png) |
| ![Attention](reports/figures/12-attention.png) | ![Error by slice](reports/figures/11-error-slices.png) |

### Training

| | |
|---|---|
| ![Learning curves](reports/figures/03-learning-curves.png) | ![Training size](reports/figures/04-training-size.png) |

All twelve figures are in [`reports/figures`](reports/figures) as PNG and PDF, and the numbers behind them are in [`reports/tables`](reports/tables).

## How it works

1. **Clean.** Three file formats are merged into one table. Token prices, entry errors and sales that bundle several properties are left out.
2. **Compare.** For each property, the last 128 sales in the same district and use are weighted by similar area and by date. Their price is the anchor.
3. **Predict.** LightGBM learns the difference from the anchor using 50 features. A PyTorch attention network reads the last 48 sales directly. The price is 60% LightGBM and 40% network.
4. **Doubt.** A third model predicts the size of the error, which sets the range and the confidence level.

## Built with

Python, Polars, NumPy, LightGBM, PyTorch, scikit-learn, Matplotlib and pytest. The site is plain HTML, CSS and JavaScript with no libraries. Estimates are computed in advance, so it needs no server.

## Structure

| Path | Contents |
|---|---|
| `src/` | Download, cleaning, features, models, evaluation, export |
| `models/` | Trained weights: `price.txt`, `doubt.txt`, `network.pt`, `settings.json` |
| `reports/` | Evaluation figures and tables |
| `tests/` | Leakage, parsing, metrics and site checks |
| `web/` | The published site |

## Run it

```bash
uv venv --python 3.12 && uv pip install -r pyproject.toml --group dev
make download
make all
make experiments
make report
make test
make serve
```

LightGBM and PyTorch clash inside one process on macOS, so each model runs as its own script.

## Limits

The price per metre is the sale price divided by the recorded area. Error is higher for farms, shops and districts with few sales, and the confidence level reflects that. Estimates are statistical and do not replace a certified valuer. This is an independent project, not affiliated with any government body.

© 2026 Abdullah Hafed Alamrani. All rights reserved. [s6.sa](https://s6.sa)
