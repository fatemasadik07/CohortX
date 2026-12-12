import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import sklearn
import streamlit as st

from db_utils import (
    ACCENT, ALERT, GREY, ML_DATASET_DIR, MODELS_DIR, MUTED, PRIMARY, REPORTS_DIR, apply_page_style,
    format_number, kpi_row, section, show_chart,
)

st.set_page_config(page_title="Model Predictions | CohortX", page_icon="5", layout="wide")
apply_page_style()
st.title("Model predictions")
st.caption("Which customers the model expects to place another order, and how well it does.")

LABEL_CANDIDATES = ["repeat_purchase", "target", "label", "will_repeat", "is_repeat_buyer", "is_repeat_customer"]
ID_CANDIDATES = ["customer_unique_id", "customer_id", "id"]


def list_model_paths():
    if not MODELS_DIR.exists():
        return []

    preferred = [
        "best_model_checkout.joblib",
        "best_model_full.joblib",
        "best_model.joblib",
    ]
    paths = [MODELS_DIR / name for name in preferred if (MODELS_DIR / name).is_file()]
    paths.extend(
        path for path in sorted(
            list(MODELS_DIR.glob("*.joblib")) + list(MODELS_DIR.glob("*.pkl"))
        )
        if path not in paths
    )
    return paths


def model_label(path):
    labels = {
        "best_model_checkout.joblib": "Checkout model (checkout-time features)",
        "best_model_full.joblib": "Full model (includes later customer information)",
        "best_model.joblib": "Legacy model",
    }
    return labels.get(path.name, path.stem.replace("_", " ").title())


@st.cache_resource
def _load_bundle(path_str: str, modified_ns: int):
    path = Path(path_str)
    obj = joblib.load(path)
    if isinstance(obj, dict) and "model" in obj:
        return {"model": obj["model"], "name": obj.get("name", path.stem),
                "threshold": obj.get("threshold"), "features": obj.get("features"),
                "feature_set": obj.get("feature_set"), "file": path.name}
    return {"model": obj, "name": path.stem, "threshold": None, "features": None,
            "feature_set": None, "file": path.name}


def load_bundle(path):
    if path is None:
        return None
    return _load_bundle(str(path), path.stat().st_mtime_ns)


def list_datasets():
    if not ML_DATASET_DIR.exists():
        return []
    return sorted(list(ML_DATASET_DIR.glob("*.csv")) + list(ML_DATASET_DIR.glob("*.parquet")))


@st.cache_data
def columns_of(path_str: str) -> list[str]:
    if path_str.endswith(".parquet"):
        return list(pd.read_parquet(path_str).columns)
    return list(pd.read_csv(path_str, nrows=0).columns)


@st.cache_data(show_spinner="Loading dataset...")
def read_dataset(path_str: str) -> pd.DataFrame:
    return pd.read_parquet(path_str) if path_str.endswith(".parquet") else pd.read_csv(path_str)


def make_compatible(estimator) -> None:
    """Workaround for: 'LogisticRegression' object has no attribute 'multi_class'.
    Happens when the model was pickled with a newer scikit-learn than the one
    installed here. For a binary model, 'auto' gives the same predictions.
    The real fix is installing the same scikit-learn version used in training."""
    steps = estimator.named_steps.values() if hasattr(estimator, "named_steps") else [estimator]
    for step in steps:
        if type(step).__name__ == "LogisticRegression" and not hasattr(step, "multi_class"):
            step.multi_class = "auto"


def get_importances(estimator, names):
    final = list(estimator.named_steps.values())[-1] if hasattr(estimator, "named_steps") else estimator
    # After one-hot encoding the model has more inputs than raw columns, so take the real names.
    if hasattr(estimator, "steps") and len(estimator.steps) > 1:
        try:
            names = [n.split("__", 1)[-1] for n in estimator[:-1].get_feature_names_out()]
        except Exception:
            pass
    if hasattr(final, "feature_importances_"):
        values, signed = np.asarray(final.feature_importances_), False
    elif hasattr(final, "coef_"):
        values, signed = np.ravel(final.coef_), True
    else:
        return None, False
    n = min(len(values), len(names))
    out = pd.DataFrame({"feature": names[:n], "value": values[:n]})
    out["size"] = out["value"].abs()
    return out, signed


model_paths = list_model_paths()
if len(model_paths) > 1:
    selected_model_path = st.sidebar.selectbox(
        "Model",
        model_paths,
        format_func=model_label,
    )
else:
    selected_model_path = model_paths[0] if model_paths else None

bundle = load_bundle(selected_model_path)
datasets = list_datasets()
if not datasets:
    st.warning(f"No CSV or Parquet file in `{ML_DATASET_DIR}`. Add the model's feature table there.")
    st.stop()

features = bundle["features"] if bundle and bundle["features"] else None
if features:
    usable = [p for p in datasets if set(features).issubset(columns_of(str(p)))]
    if usable:
        datasets = usable
overlap = [len(set(columns_of(str(p))) & set(features)) if features else 0 for p in datasets]
choice = st.sidebar.selectbox("Dataset", [p.name for p in datasets], index=int(np.argmax(overlap)))
df = read_dataset(str(ML_DATASET_DIR / choice))

id_col = next((c for c in ID_CANDIDATES if c in df.columns), None)
label_col = next((c for c in LABEL_CANDIDATES if c in df.columns and c not in (features or [])), None)
feature_cols = features or [c for c in df.select_dtypes("number").columns if c not in {id_col, label_col}]
test_only = False
if label_col:
    test_only = st.sidebar.toggle("Test set only (matches the report)", value=True)
    if test_only:
        # Same rule as the training script: the newest 20% of customers by first order date.
        if "order_purchase_timestamp" in df.columns:
            ts = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
            df = df[ts >= ts.quantile(0.80)]
        else:
            test_only = False
            st.sidebar.warning("No order_purchase_timestamp column, so all rows are shown (including training data).")
model_name = bundle["name"] if bundle else "Not found"
if bundle and bundle["feature_set"]:
    model_name = f"{bundle['feature_set'].title()} — {model_name}"

kpi_row([
    ("Model", model_name),
    ("Features used", format_number(len(feature_cols))),
    ("Saved threshold", f"{bundle['threshold']:.3f}" if bundle and bundle["threshold"] is not None else "—"),
    ("Rows in dataset", format_number(len(df)), f"from {choice}"),
])

leaky = [f for f in feature_cols if f in LABEL_CANDIDATES or f == label_col]

st.divider()

proba = None
missing = [c for c in feature_cols if c not in df.columns]
if bundle is None:
    st.info("Add the trained model to `models/best_model.joblib` to see predictions here.")
elif missing:
    st.error(
        f"`{choice}` is missing {len(missing)} of the {len(feature_cols)} features the model was trained on, "
        "so it can't be scored. Pick the right feature table in the sidebar, or regenerate it with the "
        "feature-engineering notebook."
    )
    with st.expander("Missing columns"):
        st.code("\n".join(missing))
else:
    try:
        make_compatible(bundle["model"])
        proba = bundle["model"].predict_proba(df[feature_cols])[:, 1]
    except Exception as exc:
        st.error(f"The model couldn't score this data: `{exc}`")
        st.caption(f"scikit-learn installed here: {sklearn.__version__}. Install the version the model was "
                   "trained with (`pip install scikit-learn==<version>`).")

if proba is not None:
    df = df.copy()
    df["repeat_probability"] = proba
    default = float(bundle["threshold"]) if bundle["threshold"] is not None else 0.5
    threshold = st.sidebar.slider("Decision threshold", 0.0, 1.0, round(default, 2), 0.01,
                                  help="Starts at the threshold saved with the model.")
    df["predicted_repeat"] = (df["repeat_probability"] >= threshold).astype(int)
    yes = int(df["predicted_repeat"].sum())

    kpi_row([
        ("Predicted to buy again", format_number(yes)),
        ("Predicted not to", format_number(len(df) - yes)),
        ("Predicted repeat rate", f"{100 * yes / len(df):.1f}%"),
        ("Threshold in use", f"{threshold:.2f}"),
    ])

    st.divider()
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        section("Spread of predicted probabilities", "Everyone right of the dashed line is predicted to come back.")
        df["prediction"] = df["predicted_repeat"].map({1: "Will repeat", 0: "Won't repeat"})
        fig = px.histogram(df, x="repeat_probability", color="prediction", nbins=50,
                           color_discrete_map={"Will repeat": PRIMARY, "Won't repeat": MUTED})
        fig.add_vline(x=threshold, line_dash="dash", line_color=GREY)
        fig.update_layout(
            xaxis_title="Predicted probability of another order",
            yaxis_title="Customers",
            # Force the bar baseline to 0. Plotly otherwise auto-ranges to the
            # data's min, which exaggerates the differences between bars.
            yaxis=dict(rangemode="tozero"),
        )
        show_chart(fig, 380)
    with c2:
        section("Most likely to buy again")
        top_cols = [c for c in [id_col, "repeat_probability"] if c]
        top = df.nlargest(25, "repeat_probability")[top_cols]
        st.dataframe(top, use_container_width=True, hide_index=True, height=380, column_config={
            "repeat_probability": st.column_config.ProgressColumn("Probability", format="%.2f",
                                                                  min_value=0.0, max_value=1.0)})

    if label_col:
        from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                                     precision_recall_curve, precision_score, recall_score)
        y_true = df[label_col].astype(int)
        y_pred = df["predicted_repeat"]
        st.divider()
        section("How accurate is it?",
                f"Measured on the newest 20% of customers, the test set used in the report ({len(df):,} customers the model never saw)."
                if test_only else
                "Measured on all rows shown, which include customers the model was trained on, so the scores look better than in the report.")
        kpi_row([
            ("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.3f}",
             "of predicted repeaters, share who did"),
            ("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.3f}", "of real repeaters, share we caught"),
            ("F1", f"{f1_score(y_true, y_pred, zero_division=0):.3f}"),
            ("PR-AUC", f"{average_precision_score(y_true, proba):.3f}", f"random guess ≈ {y_true.mean():.3f}"),
        ])
        c1, c2 = st.columns(2, gap="large")
        with c1:
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            fig = px.imshow(cm, text_auto=",", color_continuous_scale=[[0, "#F3F6F5"], [1, PRIMARY]],
                            x=["Won't repeat", "Will repeat"], y=["Didn't repeat", "Did repeat"],
                            labels=dict(x="Predicted", y="Actual", color="Customers"))
            fig.update_layout(coloraxis_showscale=False)
            show_chart(fig, 360)
        with c2:
            prec, rec, _ = precision_recall_curve(y_true, proba)
            fig = px.area(x=rec, y=prec, labels={"x": "Recall", "y": "Precision"})
            fig.update_traces(line_color=PRIMARY, fillcolor="rgba(15,82,87,0.12)")
            fig.add_hline(y=y_true.mean(), line_dash="dot", line_color=GREY,
                          annotation_text="random guess", annotation_position="top right")
            show_chart(fig, 360)

    imp, signed = get_importances(bundle["model"], feature_cols)
    if imp is not None:
        st.divider()
        section("What drives the prediction",
                "Coefficient size after scaling. Green pushes toward buying again, red away from it."
                if signed else "Tree-model feature importance.")
        imp = imp.nlargest(15, "size").sort_values("size")
        if signed:
            imp["direction"] = np.where(imp["value"] >= 0, "Raises probability", "Lowers probability")
            fig = px.bar(imp, x="value", y="feature", orientation="h", color="direction",
                         color_discrete_map={"Raises probability": "#2E7D5B", "Lowers probability": ALERT})
        else:
            fig = px.bar(imp, x="value", y="feature", orientation="h")
            fig.update_traces(marker_color=PRIMARY)
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        show_chart(fig, 460)

st.divider()
section("Model comparison")
results_path = REPORTS_DIR / "model_results.csv"
metrics_path = MODELS_DIR / "metrics.json"
if results_path.exists():
    comp = pd.read_csv(results_path)
    if bundle and bundle["feature_set"] and "Feature set" in comp.columns:
        comp = comp[comp["Feature set"] == bundle["feature_set"]]

    metric_cols = [c for c in ["Precision", "Recall", "F1-score", "PR-AUC"] if c in comp.columns]
    if metric_cols and not comp.empty:
        id_cols = ["Model"]
        if "Feature set" in comp.columns and comp["Feature set"].nunique() > 1:
            id_cols.insert(0, "Feature set")
        long = comp.melt(
            id_vars=id_cols,
            value_vars=metric_cols,
            var_name="metric",
            value_name="score",
        )
        fig = px.bar(
            long,
            x="metric",
            y="score",
            color="Model",
            barmode="group",
            text=long["score"].map("{:.3f}".format),
            facet_col="Feature set" if "Feature set" in id_cols else None,
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        show_chart(fig, 360)
    st.dataframe(comp, use_container_width=True, hide_index=True)
elif metrics_path.exists():
    comp = pd.DataFrame(json.loads(metrics_path.read_text())).T.reset_index().rename(columns={"index": "model"})
    cols = [c for c in ["precision", "recall", "f1", "pr_auc"] if c in comp.columns]
    if cols:
        long = comp.melt(id_vars="model", value_vars=cols, var_name="metric", value_name="score")
        fig = px.bar(long, x="metric", y="score", color="model", barmode="group",
                     text=long["score"].map("{:.2f}".format), color_discrete_map={"Logistic Regression": PRIMARY, "Random Forest": ACCENT, "XGBoost": MUTED, "Dummy": GREY})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        show_chart(fig, 360)
    st.dataframe(comp, use_container_width=True, hide_index=True)
else:
    st.caption(
        'Save `models/metrics.json` from the training notebook, e.g. '
        '`{"logistic_regression": {"precision": 0.3, "recall": 0.4, "f1": 0.34, "pr_auc": 0.25}, "xgboost": {...}}`, '
        "to compare models here."
    )