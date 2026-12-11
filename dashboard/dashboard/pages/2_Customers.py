import numpy as np
import plotly.express as px
import streamlit as st
from plotly.subplots import make_subplots

from db_utils import (
    ACCENT, EXCLUDED_STATUSES, MUTED, PRIMARY, apply_page_style, build_customer_orders,
    format_number, kpi_row, period_filter, section, show_chart,
)

st.set_page_config(page_title="Customers | CohortX", page_icon="2", layout="wide")
apply_page_style()
st.title("Customers")
st.caption("Canceled and unavailable orders are excluded. Each person is counted once, across all their orders.")
orders = build_customer_orders()
valid = orders[~orders["order_status"].isin(EXCLUDED_STATUSES)].sort_values("order_purchase_timestamp").copy()
# First vs repeat is decided on the full history, before the period filter
valid["order_rank"] = valid.groupby("customer_unique_id").cumcount() + 1
valid["customer_type"] = np.where(valid["order_rank"] == 1, "First order", "Repeat order")

period = period_filter(valid).copy()
if period.empty:
    st.info("No orders in the selected period. Widen the period in the sidebar.")
    st.stop()

per_customer = period.groupby("customer_unique_id")["order_id"].nunique()
repeat_customers = int((per_customer > 1).sum())
repeat_order_share = 100 * (period["customer_type"] == "Repeat order").mean()

kpi_row([
    ("Customers", format_number(per_customer.size)),
    ("Orders", format_number(period["order_id"].nunique())),
    ("Customers with 2+ orders", f"{100 * repeat_customers / per_customer.size:.1f}%",
     f"{format_number(repeat_customers)} customers in this period"),
    ("Orders from returning customers", f"{repeat_order_share:.1f}%"),
])

st.divider()
section("First vs. repeat orders by month",
        "Almost every order comes from a first-time buyer. The line shows the repeat share each month.")
period["month"] = period["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
m = (
    period.groupby(["month", "customer_type"]).size().unstack(fill_value=0)
    .reindex(columns=["First order", "Repeat order"], fill_value=0).reset_index()
)
m["repeat_share"] = 100 * m["Repeat order"] / (m["First order"] + m["Repeat order"])
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_bar(x=m["month"], y=m["First order"], name="First orders", marker_color=MUTED, secondary_y=False)
fig.add_bar(x=m["month"], y=m["Repeat order"], name="Repeat orders", marker_color=ACCENT, secondary_y=False)
fig.add_scatter(x=m["month"], y=m["repeat_share"], name="Repeat share (%)", mode="lines+markers",
                line=dict(color=PRIMARY, width=3), secondary_y=True)
fig.update_layout(barmode="stack")
fig.update_yaxes(title_text="Orders", secondary_y=False)
fig.update_yaxes(title_text="Repeat share (%)", showgrid=False, rangemode="tozero", secondary_y=True)
fig.update_xaxes(dtick="M2", tickformat="%b\n%Y")
show_chart(fig, 420)

st.divider()
c1, c2 = st.columns(2, gap="large")
with c1:
    geo = (
        period.drop_duplicates("customer_unique_id").groupby("customer_state").size()
        .reset_index(name="customers").sort_values("customers", ascending=False)
    )
    geo["share"] = 100 * geo["customers"] / geo["customers"].sum()
    top3 = geo.head(3)["share"].sum()
    section("Top 10 states", f"The top three states hold {top3:.0f}% of all customers.")
    top = geo.head(10).sort_values("customers")
    fig = px.bar(top, x="customers", y="customer_state", orientation="h",
                 text=top["share"].map("{:.1f}%".format))
    fig.update_traces(marker_color=PRIMARY, textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_visible=False, yaxis_title=None)
    show_chart(fig, 380)
with c2:
    section("Orders per customer", "Log scale, so the small repeat groups stay visible.")
    bucket = per_customer.clip(upper=4).map(lambda n: "4+" if n >= 4 else str(n))
    freq = bucket.value_counts().reindex(["1", "2", "3", "4+"], fill_value=0).reset_index()
    freq.columns = ["orders", "customers"]
    freq["share"] = 100 * freq["customers"] / freq["customers"].sum()
    fig = px.bar(freq, x="orders", y="customers", log_y=True, text=freq["share"].map("{:.1f}%".format))
    fig.update_traces(marker_color=[PRIMARY, ACCENT, ACCENT, ACCENT], textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_title="Orders placed", yaxis_title="Customers")
    show_chart(fig, 380)
