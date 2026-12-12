"""
CohortX — E-Commerce Customer Intelligence Dashboard
Run with:  uv run streamlit run dashboard/Home.py
"""

import streamlit as st

from db_utils import (
    EXCLUDED_STATUSES, RAW_DIR, RAW_FILES, apply_page_style, build_customer_orders,
    format_currency, format_number, kpi_row, page_path, raw_file_exists, section,
)

st.set_page_config(page_title="CohortX · Olist Customer Comeback", page_icon="📊", layout="wide")
apply_page_style()
st.markdown("""
<style>
[class*="st-key-nav-"] { background: rgba(47,143,138,0.10); border: 1px solid rgba(47,143,138,0.28) !important; border-radius: 12px; padding: 14px 16px 6px; min-height: 150px; }
[class*="st-key-nav-"]:hover { background: rgba(47,143,138,0.16); }

/* Space between the title and the lead paragraph */
[data-testid="stHeading"] h1 { padding-bottom: 1rem !important; }
.lead { margin-top: 0.5rem !important; line-height: 1.7; }
</style>
""", unsafe_allow_html=True)

missing = [name for name in RAW_FILES if not raw_file_exists(name)]
if missing:
    st.title("Olist Customer Comeback")
    st.error(f"{len(missing)} raw file(s) are missing from `{RAW_DIR}`:")
    st.code("\n".join(RAW_FILES[n] for n in missing))
    st.stop()

orders = build_customer_orders()
valid = orders[~orders["order_status"].isin(EXCLUDED_STATUSES)]
delivered = valid[valid["order_status"] == "delivered"]
per_customer = valid.groupby("customer_unique_id")["order_id"].nunique()
one_time_share = 100 * (per_customer == 1).mean()
avg_order_value = delivered.groupby("order_id")["order_value"].sum().mean()

# Title lives inside the left column so the big stat lines up with it
left, right = st.columns([3, 2], gap="large", vertical_alignment="center")
with left:
    st.title("Olist Customer Comeback")
    st.markdown(
        f"""<p class="lead">Olist sold to almost <b>{per_customer.size / 1000:,.0f}k</b> customers across Brazil,
        but only a tiny fraction ever came back for a second order. This dashboard shows who buys, what they buy,
        and which customers a model thinks are most likely to return.</p>""",
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        f'<div class="big-stat">{one_time_share:.1f}%</div>'
        '<div class="kpi-label">of customers bought exactly once</div>',
        unsafe_allow_html=True,
    )

st.divider()
kpi_row([
    ("Customers", format_number(per_customer.size)),
    ("Orders", format_number(valid["order_id"].nunique())),
    ("Revenue from delivered orders", format_currency(delivered["order_value"].sum())),
    ("Average order value", format_currency(avg_order_value)),
])

st.divider()
section("Explore")
PAGES = [
    ("1", "Revenue", "Monthly sales, order value and how customers pay."),
    ("2", "Customers", "Where customers live and how few come back."),
    ("3", "Products", "Top categories, prices and review scores."),
    ("4", "Customer segments", "Groups of customers and what to do with each."),
    ("5", "Model predictions", "Who the model expects to buy again, and how accurate it is."),
]
cols = st.columns(len(PAGES))
for col, (prefix, label, desc) in zip(cols, PAGES):
    with col.container(border=True, key=f"nav-{prefix}"):
        path = page_path(prefix)
        if path:
            st.page_link(path, label=label)
        else:
            st.markdown(f"**{label}**")
        st.caption(desc)