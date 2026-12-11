import plotly.express as px
import streamlit as st
from plotly.subplots import make_subplots

from db_utils import (
    MUTED, PRIMARY, apply_page_style, build_order_value_table, change_vs, format_currency,
    format_number, kpi_row, load_raw, period_filter, pretty, raw_file_exists, section, show_chart,
)

st.set_page_config(page_title="Revenue | CohortX", page_icon=".", layout="wide")
apply_page_style()
st.title("Revenue")
st.caption("Delivered orders only. Revenue = item price + freight.")

orders = build_order_value_table()
delivered = period_filter(orders[orders["order_status"] == "delivered"]).copy()
if delivered.empty:
    st.info("No delivered orders in the selected period. Widen the period in the sidebar.")
    st.stop()

delivered["month"] = delivered["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
monthly = (
    delivered.groupby("month")
    .agg(revenue=("order_value", "sum"), orders=("order_id", "nunique"))
    .reset_index()
)
monthly["aov"] = monthly["revenue"] / monthly["orders"]

last = monthly.iloc[-1]
prev = monthly.iloc[-2]["revenue"] if len(monthly) > 1 else None
sub, trend = change_vs(last["revenue"], prev)
kpi_row([
    ("Total revenue", format_currency(delivered["order_value"].sum())),
    ("Delivered orders", format_number(delivered["order_id"].nunique())),
    ("Average order value", format_currency(delivered["order_value"].mean())),
    (f"Revenue in {last['month']:%b %Y}", format_currency(last["revenue"]), sub, trend),
])

st.divider()
peak = monthly.loc[monthly["revenue"].idxmax()]
section("Revenue and orders by month",
        f"Bars are orders, the line is revenue. The best month was {peak['month']:%B %Y}.")
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_bar(x=monthly["month"], y=monthly["orders"], name="Orders", marker_color=MUTED, secondary_y=False)
fig.add_scatter(x=monthly["month"], y=monthly["revenue"], name="Revenue (R$)", mode="lines+markers",
                line=dict(color=PRIMARY, width=3), secondary_y=True)
fig.update_yaxes(title_text="Orders", secondary_y=False)
fig.update_yaxes(title_text="Revenue (R$)", showgrid=False, secondary_y=True)
fig.update_xaxes(dtick="M2", tickformat="%b\n%Y")
show_chart(fig, 420)

st.divider()
c1, c2 = st.columns(2, gap="large")
with c1:
    section("Average order value", "Stable around the same level: growth came from more orders, not bigger baskets.")
    fig = px.line(monthly, x="month", y="aov", markers=True)
    fig.update_traces(line=dict(color=PRIMARY, width=3))
    fig.update_layout(xaxis_title=None, yaxis_title="R$ per order")
    fig.update_xaxes(dtick="M3", tickformat="%b\n%Y")
    show_chart(fig, 320)
with c2:
    section("How customers pay", "Share of revenue by payment method.")
    if raw_file_exists("payments"):
        pay = load_raw("payments")
        pay = pay[pay["order_id"].isin(delivered["order_id"]) & (pay["payment_type"] != "not_defined")]
        summ = pay.groupby("payment_type")["payment_value"].sum().reset_index()
        summ["share"] = 100 * summ["payment_value"] / summ["payment_value"].sum()
        summ["payment_type"] = pretty(summ["payment_type"])
        summ = summ.sort_values("share")
        fig = px.bar(summ, x="share", y="payment_type", orientation="h",
                     text=summ["share"].map("{:.1f}%".format))
        fig.update_traces(marker_color=PRIMARY, textposition="outside", cliponaxis=False)
        fig.update_layout(xaxis_title=None, yaxis_title=None, xaxis_visible=False)
        show_chart(fig, 320)
    else:
        st.info("Add `olist_order_payments_dataset.csv` to `data/raw/` to see payment methods.")
