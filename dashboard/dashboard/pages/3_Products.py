import plotly.express as px
import streamlit as st

from db_utils import (
    ALERT, GREY, PRIMARY, apply_page_style, build_product_lookup, format_currency, format_number,
    kpi_row, load_raw, period_filter, raw_file_exists, section, show_chart,
)

st.set_page_config(page_title="Products | CohortX", page_icon="3", layout="wide")
apply_page_style()
st.title("Products")
st.caption("Delivered orders only. Revenue here is item price, without freight.")

items = load_raw("order_items")
orders = load_raw("orders")[["order_id", "order_status", "order_purchase_timestamp"]]
items = items.merge(orders, on="order_id", how="left")
items = period_filter(items[items["order_status"] == "delivered"])
items = items.merge(build_product_lookup()[["product_id", "category"]], on="product_id", how="left")
items["category"] = items["category"].fillna("Unknown")

if items.empty:
    st.info("No delivered items in the selected period. Widen the period in the sidebar.")
    st.stop()

kpi_row([
    ("Product revenue", format_currency(items["price"].sum())),
    ("Units sold", format_number(len(items))),
    ("Distinct products sold", format_number(items["product_id"].nunique())),
    ("Categories", format_number(items["category"].nunique())),
])

cat = (
    items.groupby("category")
    .agg(revenue=("price", "sum"), units=("order_item_id", "count"), avg_price=("price", "mean"))
    .reset_index()
)
cat["share"] = 100 * cat["revenue"] / cat["revenue"].sum()

st.divider()
c1, c2 = st.columns(2, gap="large")
with c1:
    top = cat.nlargest(12, "revenue").sort_values("revenue")
    section("Top 12 categories by revenue",
            f"These 12 make up {top['share'].sum():.0f}% of product revenue.")
    fig = px.bar(top, x="revenue", y="category", orientation="h", text=top["share"].map("{:.1f}%".format),
                 hover_data={"units": ":,", "avg_price": ":.2f"})
    fig.update_traces(marker_color=PRIMARY, textposition="outside", cliponaxis=False)
    fig.update_layout(xaxis_visible=False, yaxis_title=None)
    show_chart(fig, 460)

with c2:
    section("Price vs. customer rating",
            "Each bubble is a category with at least 100 reviews; size = revenue. Labeled: the five lowest-rated.")
    if raw_file_exists("reviews"):
        reviews = load_raw("reviews").drop_duplicates("order_id", keep="last")[["order_id", "review_score"]]
        rated = items.drop_duplicates(["order_id", "category"]).merge(reviews, on="order_id", how="inner")
        r = rated.groupby("category").agg(avg_score=("review_score", "mean"), n=("review_score", "size")).reset_index()
        r = r[r["n"] >= 100].merge(cat[["category", "avg_price", "revenue"]], on="category")
        worst = set(r.nsmallest(5, "avg_score")["category"])
        r["label"] = r["category"].where(r["category"].isin(worst), "")
        r["group"] = r["category"].isin(worst).map({True: "Lowest rated", False: "Other"})
        fig = px.scatter(r, x="avg_price", y="avg_score", size="revenue", text="label", color="group",
                         hover_name="category", log_x=True, size_max=38,
                         color_discrete_map={"Lowest rated": ALERT, "Other": PRIMARY},
                         hover_data={"label": False, "group": False, "n": ":,", "revenue": ":,.0f"})
        fig.update_traces(textposition="top center", textfont=dict(size=11, color=GREY))
        fig.add_hline(y=r["avg_score"].mean(), line_dash="dot", line_color=GREY)
        fig.update_layout(xaxis_title="Average item price (R$, log scale)", yaxis_title="Average review score",
                          showlegend=False)
        show_chart(fig, 460)
    else:
        st.info("Add `olist_order_reviews_dataset.csv` to `data/raw/` to see ratings.")

st.divider()
section("Best-selling products", "Olist product names are anonymized, so products are shown by category and a short ID.")
prod = (
    items.groupby(["product_id", "category"])
    .agg(units=("order_item_id", "count"), revenue=("price", "sum"), avg_price=("price", "mean"))
    .reset_index().nlargest(15, "revenue")
)
prod.insert(0, "rank", range(1, len(prod) + 1))
prod["product"] = prod["product_id"].str[:8]
st.dataframe(
    prod[["rank", "category", "product", "units", "avg_price", "revenue"]],
    use_container_width=True, hide_index=True,
    column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "category": "Category",
        "product": st.column_config.TextColumn("Product ID", help="First 8 characters of product_id"),
        "units": st.column_config.NumberColumn("Units", format="%d"),
        "avg_price": st.column_config.NumberColumn("Avg price", format="R$ %.2f"),
        "revenue": st.column_config.ProgressColumn("Revenue", format="R$ %.0f", min_value=0,
                                                   max_value=float(prod["revenue"].max())),
    },
)
