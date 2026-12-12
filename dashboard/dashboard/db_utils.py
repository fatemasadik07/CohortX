"""
db_utils.py
Shared data loading, theme and UI helpers for the CohortX dashboard.
Every page imports from here, so style and file names live in one place.
"""

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ML_DATASET_DIR = PROJECT_ROOT / "data" / "ml_dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PAGES_DIR = Path(__file__).resolve().parent / "pages"

RAW_FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

DATE_COLUMNS = {
    "orders": [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
    "reviews": ["review_creation_date", "review_answer_timestamp"],
}

# Olist has only a handful of orders per month before Jan 2017 and after
# Aug 2018. Including them creates fake dips at both ends of every chart.
FIRST_MONTH = "2017-01"
LAST_MONTH = "2018-08"
EXCLUDED_STATUSES = ["canceled", "unavailable"]

# ---------------------------------------------------------------------------
# Palette (deep petrol + mango, picked for a Brazilian retail story)
# ---------------------------------------------------------------------------
INK = "#1B2430"
PRIMARY = "#1F7A7A"
ACCENT = "#F2A541"
MUTED = "#A7CCC9"
ALERT = "#C8553D"
GREY = "#6B7785"
COLORWAY = [PRIMARY, ACCENT, "#5B8E7D", ALERT, "#3E6990", "#B5838D", "#8D99AE", "#E9C46A"]


def _register_plotly_theme() -> None:
    pio.templates["cohortx"] = go.layout.Template(
        layout=dict(
            font=dict(family="Inter, 'Segoe UI', sans-serif", size=13),
            colorway=COLORWAY,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis=dict(showgrid=False, linecolor="#DDE3E2", ticks="", title=dict(font=dict(color=GREY))),
            yaxis=dict(gridcolor="#EEF2F1", zeroline=False, title=dict(font=dict(color=GREY))),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=dict(text="")),
            hoverlabel=dict(bgcolor="white", font_size=12),
            bargap=0.25,
        )
    )
    pio.templates.default = "plotly_white+cohortx"


_register_plotly_theme()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def raw_file_exists(name: str) -> bool:
    return (RAW_DIR / RAW_FILES[name]).exists()


@st.cache_data(show_spinner="Loading data...")
def load_raw(name: str) -> pd.DataFrame:
    """Load one raw Olist CSV by its short key (see RAW_FILES)."""
    path = RAW_DIR / RAW_FILES[name]
    if not path.exists():
        st.error(f"`data/raw/{RAW_FILES[name]}` is missing. Download the Olist CSVs from Kaggle into `data/raw/`.")
        st.stop()
    df = pd.read_csv(path)
    for col in DATE_COLUMNS.get(name, []):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


@st.cache_data(show_spinner="Building order table...")
def build_order_value_table() -> pd.DataFrame:
    """One row per order: status, timestamps, item price/freight totals."""
    orders = load_raw("orders")
    items = load_raw("order_items")
    totals = (
        items.groupby("order_id")
        .agg(price=("price", "sum"), freight_value=("freight_value", "sum"), n_items=("order_item_id", "count"))
        .reset_index()
    )
    totals["order_value"] = totals["price"] + totals["freight_value"]
    return orders.merge(totals, on="order_id", how="left")


@st.cache_data(show_spinner="Joining customers to orders...")
def build_customer_orders() -> pd.DataFrame:
    return build_order_value_table().merge(load_raw("customers"), on="customer_id", how="left")


def pretty(series: pd.Series) -> pd.Series:
    """bed_bath_table -> Bed bath table"""
    return series.astype(str).str.replace("_", " ").str.strip().str.capitalize()


@st.cache_data(show_spinner="Joining products and categories...")
def build_product_lookup() -> pd.DataFrame:
    products = load_raw("products")
    if raw_file_exists("category_translation"):
        cats = load_raw("category_translation")
        products = products.merge(cats, on="product_category_name", how="left")
        raw = products["product_category_name_english"].fillna(products["product_category_name"])
    else:
        raw = products["product_category_name"]
    products["category"] = pretty(raw.fillna("unknown"))
    return products


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def format_currency(value: float) -> str:
    try:
        if abs(value) >= 1_000_000:
            return f"R$ {value / 1_000_000:,.2f}M"
        return f"R$ {value:,.2f}"
    except (TypeError, ValueError):
        return "—"


def format_number(value: float) -> str:
    try:
        return f"{value:,.0f}"
    except (TypeError, ValueError):
        return "—"


def change_vs(curr, prev):
    """Returns (text, 'up'|'down') for a month-over-month change, or (None, None)."""
    if prev is None or not prev:
        return None, None
    pct = 100 * (curr - prev) / prev
    return f"{'▲' if pct >= 0 else '▼'} {abs(pct):.1f}% vs previous month", ("up" if pct >= 0 else "down")


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li {{ font-family: 'Inter', 'Segoe UI', sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Sora', 'Segoe UI', sans-serif !important; letter-spacing: -0.01em; }}
h1 {{ font-size: 2.1rem !important; font-weight: 700 !important; padding-bottom: 0.1rem !important; }}
h4 {{ font-size: 1.08rem !important; font-weight: 600 !important; margin-top: 0.6rem; }}
.block-container {{ padding-top: 2.2rem; max-width: 1320px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid rgba(128,128,128,0.2); }}
hr {{ margin: 1.6rem 0 !important; border-color: rgba(128,128,128,0.2) !important; }}

.kpi {{ border-left: 3px solid #2F8F8A; padding: 2px 0 4px 14px; }}
.kpi-label {{ font-size: 0.86rem; opacity: 0.7; }}
.kpi-value {{ font-family: 'Sora', sans-serif; font-size: 1.85rem; font-weight: 600; line-height: 1.25; overflow-wrap: break-word; word-break: break-word; }}
.kpi-value.kpi-value-text {{ font-size: 1.3rem; }}
.kpi-sub {{ font-size: 0.8rem; opacity: 0.7; }}
.kpi-sub.up {{ color: #2E9E6B; opacity: 1; }}
.kpi-sub.down {{ color: {ALERT}; opacity: 1; }}
.note {{ font-size: 0.9rem; opacity: 0.7; margin: -0.5rem 0 0.6rem; max-width: 75ch; }}
.lead {{ font-size: 1.15rem; opacity: 0.85; max-width: 68ch; line-height: 1.55; }}
.big-stat {{ font-family: 'Sora', sans-serif; font-size: 4.2rem; font-weight: 700; color: #2F8F8A; line-height: 1; }}

/* Project name at the top of the sidebar */
[data-testid="stSidebarNav"]::before {{
    content: "E-Commerce\\A Customer Intelligence";
    white-space: pre-line;
    display: block;
    padding: 0 1rem 0.9rem;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid rgba(47,143,138,0.25);
    font-family: 'Sora', 'Segoe UI', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    line-height: 1.25;
    letter-spacing: -0.01em;
    background: linear-gradient(90deg, #2F8F8A, #5CC3B8);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}}

/* Hide the little link icon Streamlit puts next to headings */
[data-testid="stHeaderActionElements"] {{ display: none !important; }}
</style>
"""


def apply_page_style() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def kpi_row(items) -> None:
    """items: list of (label, value[, subtext[, 'up'|'down']])"""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label, value, *rest = item
        sub = rest[0] if rest else None
        trend = rest[1] if len(rest) > 1 else ""
        sub_html = f'<div class="kpi-sub {trend or ""}">{sub}</div>' if sub else ""
        # title= gives a native tooltip on hover as a backup; the value also
        # wraps (see .kpi-value CSS) instead of being cut off with an
        # ellipsis, so long text like a model name is fully visible either way.
        safe_value = html.escape(str(value), quote=True)
        long_text = isinstance(value, str) and len(value) > 10
        value_class = "kpi-value kpi-value-text" if long_text else "kpi-value"
        col.markdown(
            f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="{value_class}" title="{safe_value}">{value}</div>{sub_html}</div>',
            unsafe_allow_html=True,
        )


def section(title: str, note: str | None = None) -> None:
    st.markdown(f"#### {title}")
    if note:
        st.markdown(f'<div class="note">{note}</div>', unsafe_allow_html=True)


def show_chart(fig, height: int = 380) -> None:
    fig.update_layout(height=height)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def period_filter(df: pd.DataFrame, col: str = "order_purchase_timestamp") -> pd.DataFrame:
    """Sidebar month-range slider shared by all pages (keeps its value across pages)."""
    months = pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M")
    labels = [m.strftime("%b %Y") for m in months]
    saved = st.session_state.get("period_saved", (labels[0], labels[-1]))
    if saved[0] not in labels or saved[1] not in labels:
        saved = (labels[0], labels[-1])

    value = st.sidebar.select_slider("Period", options=labels, value=saved)
    if not isinstance(value, (tuple, list)):
        value = (value, value)
    start, end = value
    st.session_state["period_saved"] = (start, end)

    lo = months[labels.index(start)].start_time
    hi = months[labels.index(end)].end_time
    return df[(df[col] >= lo) & (df[col] <= hi)]


def page_path(prefix: str) -> str | None:
    """Find pages/<prefix>_*.py whatever emoji the file name has."""
    hits = sorted(PAGES_DIR.glob(f"{prefix}_*.py"))
    return f"pages/{hits[0].name}" if hits else None