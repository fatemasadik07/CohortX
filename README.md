# Olist Customer Comeback

An analytics and machine-learning project using the Brazilian E-Commerce Public Dataset by Olist. It includes SQL queries, an ML feature pipeline, model training, a Streamlit dashboard, and a legacy FastAPI prediction endpoint.

Run the commands below from the repository root, the directory containing this README. If a separate `olist_customer_comeback/` checkout is present inside the repository, it is independent; these commands use files in the outer repository.

## Prediction task

The current source pipeline predicts whether a customer places another order within 180 days of their first valid order.

- One row represents one customer and their first valid order.
- The label is `1` when the customer places another order on a later day within 180 days; otherwise it is `0`.
- The split is chronological. A 180-day purge prevents training labels from overlapping the test period.
- The `checkout` feature set uses information available when the first order is placed.
- The `full` feature set also uses delivery and review information, which is only available later.

Repeat purchases are uncommon in this dataset, so the training report emphasizes PR-AUC, precision, recall, and F1 rather than accuracy alone.

## Dataset

The project uses the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), covering orders placed between 2016 and 2018. Place the following CSV files in `data/raw/` if they are not already present:

| File | Used for |
| --- | --- |
| `olist_customers_dataset.csv` | Customer identifiers and states |
| `olist_orders_dataset.csv` | Order status and timestamps |
| `olist_order_items_dataset.csv` | Items, prices, and products |
| `olist_order_payments_dataset.csv` | Payment types and installments |
| `olist_order_reviews_dataset.csv` | First-order review features |
| `olist_products_dataset.csv` | Product categories |
| `product_category_name_translation.csv` | English category names |
| `olist_sellers_dataset.csv` | Required by the dashboard's raw-file check |

The geolocation CSV is not required. `customer_id` is generated per order; use `customer_unique_id` to identify a customer across orders. The dataset retains its own license and is not covered by this repository's MIT license.

## Repository layout

```text
api/
  main.py                         Legacy FastAPI endpoint
dashboard/
  dashboard/
    Home.py                       Streamlit entry point
    db_utils.py                   Shared data paths and dashboard helpers
    pages/
      1_Revenue.py
      2_Customers.py
      3_Products.py
      4_Customer_Segments.py
      5_Model_Predictions.py
data/
  raw/                             Olist source CSVs
  ml_dataset/                     Generated ML feature tables
database/
  load_data.py                    Placeholder; no loader is implemented yet
  schema.sql                      Placeholder; no schema is implemented yet
models/
  best_model.joblib               Legacy model used by the API
  best_model_checkout.joblib      Generated checkout model
  best_model_full.joblib          Generated full model
notebooks/
  01_EDA_raw_data.ipynb
  02_data_understanding_and_cleaning.ipynb
  03_exploratory_data_analysis.ipynb
  04_first_purchase_feature_engineering.ipynb
  05_repeat_purchase_prediction.ipynb
reports/
  model_results.csv               Generated model comparison
sql/                               SQL analytics queries
src/olist_customer_comeback/
  dataset.py
  feature_engineering.py
  paths.py
  pipeline.py
  train_pipeline.py
tests/
```

The current source training pipeline writes `data/ml_dataset/first_order_dataset.csv`, `models/best_model_checkout.joblib`, `models/best_model_full.joblib`, and `reports/model_results.csv`.

## Setup

Python 3.11 or newer is required.

### With uv

```bash
uv sync
```

### With pip

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Build the dataset and train models

Run these commands from the repository root.

```bash
PYTHONPATH=src python -m olist_customer_comeback.pipeline
PYTHONPATH=src python -m olist_customer_comeback.train_pipeline
```

The pipeline creates `data/ml_dataset/first_order_dataset.csv`. Training evaluates both feature sets using chronological time-series cross-validation and saves their selected models and the comparison report.

For Windows PowerShell, set the source path before running the commands:

```powershell
$env:PYTHONPATH = "src"
python -m olist_customer_comeback.pipeline
python -m olist_customer_comeback.train_pipeline
```

Training can take several minutes because it evaluates multiple models with cross-validation.

## Run the dashboard

```bash
python -m streamlit run dashboard/dashboard/Home.py
```

Open [http://localhost:8501](http://localhost:8501). The overview, revenue, customer, segment, and product pages read the CSVs in `data/raw/`. The Model Predictions page reads generated feature tables from `data/ml_dataset/`, offers a model selector when multiple model files are available, and shows comparisons from `reports/model_results.csv`.

The checkout model is the default choice for predictions made soon after a first order. The full model uses delivery and review information, so it is only appropriate once that information is available. If you replace source CSVs while Streamlit is running, clear its cache or restart the app to reload them.

## Run the legacy API

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive API documentation.

The current API is a legacy endpoint: it loads `models/best_model.joblib` and accepts its older feature schema. The current source training pipeline creates the separate checkout/full models and does not update that API artifact.

## SQL and database status

The `sql/` directory contains queries for purchase frequency, revenue, average order value, product performance, and repeat-purchase patterns. The files `database/load_data.py` and `database/schema.sql` are currently empty placeholders, so there is not yet a working command to create and populate a SQLite database for those queries.

## Notebooks and tests

The notebooks document data understanding, cleaning, exploratory analysis, feature engineering, and model evaluation. The newer feature-engineering and prediction notebooks call the same `src` pipeline used by the commands above.

Run tests with uv:

```bash
uv run pytest
```

Or, in a pip environment, install the development test dependencies (`pytest` and `httpx`) and run:

```bash
python -m pytest
```

## Limitations

- The source data covers one marketplace and the 2016-2018 period; results may not generalize to other time periods or businesses.
- Repeat buyers are a small minority, so individual predictions are uncertain.
- The `full` feature set includes information that is unavailable immediately after checkout.

See [LICENSE](./LICENSE) for this project's license.
