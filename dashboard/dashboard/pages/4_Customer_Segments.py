"""
Customer segments.

Why not classic RFM quartiles: ~97% of Olist customers have exactly one order,
so splitting Frequency into 4 quartiles puts identical customers into different
groups at random (that's why every segment came out at ~25%). Here frequency is
treated as what it really is in this data: one order vs. two or more.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from db_utils import (
    ACCENT, ALERT, MUTED, PRIMARY, apply_page_style, build_customer_orders, format_currency,
    format_number, kpi_row, section, show_chart,
)

st.set_page_config(page_title="Customer Segments | CohortX", page_icon="4", layout="wide")
apply_page_style()
st.title("Customer segments")
st.caption("Built from each customer's full delivered-order history (the period filter doesn't apply here).")

SEGMENTS = {
    "Loyal, active": ("#0F5257", "Reward and keep close: early access, loyalty perks."),
    "Loyal, lapsing": ("#5B8E7D", "Win back with a personal offer before they drift away."),
    "Promising newcomers": (ACCENT, "Push a second order soon: related products, small discount."),
    "New low spenders": ("#E9C46A", "Cheap nudges only: email, free-shipping threshold."),
    "Lost big spenders": (ALERT, "Worth one targeted win-back campaign; ask why they left."),
    "Hibernating": ("#B8C2C0", "Lowest priority; include only in broad campaigns."),
}
ORDER = list(SEGMENTS)

orders = build_customer_orders()
delivered = orders[orders["order_status"] == "delivered"]
if delivered.empty:
    st.info("No delivered orders found.")
    st.stop()

cust = (
    delivered.groupby("customer_unique_id")
    .agg(last_order=("order_purchase_timestamp", "max"), frequency=("order_id", "nunique"),
         monetary=("order_value", "sum"))
    .reset_index()
)
snapshot = cust["last_order"].max() + pd.Timedelta(days=1)
cust["recency"] = (snapshot - cust["last_order"]).dt.days

r_cut, m_cut = cust["recency"].median(), cust["monetary"].median()
repeat = cust["frequency"] >= 2
recent = cust["recency"] <= r_cut
high = cust["monetary"] >= m_cut
cust["segment"] = np.select(
    [repeat & recent, repeat & ~recent, recent & high, recent & ~high, ~recent & high],
    ORDER[:5], default="Hibernating",
)

kpi_row([
    ("Customers", format_number(len(cust))),
    ("One-time buyers", f"{100 * (~repeat).mean():.1f}%"),
    ("Median days since last order", f"{r_cut:.0f}"),
    ("Median spend per customer", format_currency(m_cut)),
])
st.markdown(
    f'<div class="note" style="margin-top: 1rem;">Recent = last order within {r_cut:.0f} days of the data\'s end. '
    f'High value = spent at least {format_currency(m_cut)}. Loyal = 2+ orders.</div>',
    unsafe_allow_html=True,
)

summ = (
    cust.groupby("segment")
    .agg(customers=("customer_unique_id", "count"), revenue=("monetary", "sum"),
         avg_orders=("frequency", "mean"), avg_spend=("monetary", "mean"), median_recency=("recency", "median"))
    .reindex(ORDER).dropna(subset=["customers"]).reset_index()
)
summ["pct_customers"] = 100 * summ["customers"] / summ["customers"].sum()
summ["pct_revenue"] = 100 * summ["revenue"] / summ["revenue"].sum()
summ["action"] = summ["segment"].map(lambda s: SEGMENTS[s][1])

st.divider()
section("Share of customers vs. share of revenue",
        "Where a dark bar is longer than the light one, that group earns more than its size suggests.")
long = summ.melt(id_vars="segment", value_vars=["pct_customers", "pct_revenue"], var_name="metric", value_name="pct")
long["metric"] = long["metric"].map({"pct_customers": "% of customers", "pct_revenue": "% of revenue"})
fig = px.bar(long, x="pct", y="segment", color="metric", barmode="group", orientation="h",
             text=long["pct"].map("{:.1f}%".format),
             category_orders={"segment": ORDER, "metric": ["% of customers", "% of revenue"]},
             color_discrete_map={"% of customers": MUTED, "% of revenue": PRIMARY})
fig.update_traces(textposition="outside", cliponaxis=False)
fig.update_layout(xaxis_visible=False, yaxis_title=None)
show_chart(fig, 430)

st.divider()
section("What each segment looks like, and what to do")
st.dataframe(
    summ[["segment", "customers", "pct_customers", "avg_orders", "avg_spend", "median_recency", "action"]],
    use_container_width=True, hide_index=True,
    column_config={
        "segment": "Segment",
        "customers": st.column_config.NumberColumn("Customers", format="%d"),
        "pct_customers": st.column_config.NumberColumn("% of customers", format="%.1f%%"),
        "avg_orders": st.column_config.NumberColumn("Avg orders", format="%.2f"),
        "avg_spend": st.column_config.NumberColumn("Avg spend", format="R$ %.0f"),
        "median_recency": st.column_config.NumberColumn("Days since last order", format="%d"),
        "action": st.column_config.TextColumn("Suggested action", width="large"),
    },
)

st.divider()
section("Recency vs. spend", "All loyal customers plus a sample of one-time buyers. Spend is on a log scale.")
one_time = cust[~repeat]
sample = pd.concat([cust[repeat], one_time.sample(min(4000, len(one_time)), random_state=42)])
fig = px.scatter(sample, x="recency", y="monetary", color="segment", opacity=0.6, log_y=True,
                 category_orders={"segment": ORDER},
                 color_discrete_map={k: v[0] for k, v in SEGMENTS.items()},
                 labels={"recency": "Days since last order", "monetary": "Total spend (R$)"})
fig.update_traces(marker=dict(size=6))
show_chart(fig, 460)
