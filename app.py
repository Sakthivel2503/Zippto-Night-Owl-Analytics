"""Zippto M5 dashboard. Run: streamlit run app.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).parent / "01_CLEANED_DATA"
NIGHT_END = 4  # night = 00:00 to 03:59, as in the Power BI measures
EXPERIMENT_START = pd.Timestamp("2026-09-28")
# Contribution margin, from experiment_analysis.ipynb
TAKE_RATE, PACKAGING, STORE_NIGHT_COST, NIGHTS = 0.22, 7.0, 2300, 56
BANDS = ["Night", "Morning", "Afternoon", "Evening"]
COLORS = {"Night": "#9b3ff5", "Morning": "#22c7f2", "Afternoon": "#4f7cff", "Evening": "#ffc857"}

def read(name):
    return pd.read_csv(DATA / f"{name}.csv")

def load():
    o = read("orders_cleaned")
    o["time"] = pd.to_datetime(o.created_at_ist, format="mixed")
    o = o[~o.is_test].merge(read("experiment_assignment_cleaned")[["customer_id", "experiment_group"]],
                            on="customer_id", how="left")
    o["group"] = o.experiment_group.fillna("Unassigned")
    o["hour"] = o.time.dt.hour
    o["band"] = np.select([o.hour < NIGHT_END, o.hour < 12, o.hour < 18],
                          BANDS[:3], default=BANDS[3])
    o["week"] = o.time.dt.to_period("W").dt.start_time.dt.date
    o["delivered"] = o.status.eq("DELIVERED")
    o["on_time"] = (o.delivered_minutes <= o.promised_minutes).astype(float)
    o.loc[o.delivered_minutes.isna(), "on_time"] = np.nan
    rider = read("cost_rider_by_hour").set_index("hour").rider_cost_per_order
    o["margin"] = (TAKE_RATE * (o.gmv - o.discount) + o.delivery_fee
                   - o.hour.map(rider) - PACKAGING)
    # Night store cost, shared equally by each city's night orders in the experiment
    stores = read("stores_cleaned")
    fixed = stores[stores.night_enabled].groupby("city").size() * NIGHTS * STORE_NIGHT_COST
    night = o.delivered & o.band.eq("Night") & (o.time >= EXPERIMENT_START)
    per_order = fixed / o[night].groupby("city").size()
    o["store_cost"] = o.city.map(per_order).where(night)
    return o

def assignments():
    return read("experiment_assignment_cleaned").merge(read("customers_cleaned")[["customer_id", "city"]],
                                               on="customer_id")

def experiment(df, assigned):
    """Delivered orders since the experiment began, per assigned customer."""
    d = df[df.delivered & (df.time >= EXPERIMENT_START)]
    users = assigned.groupby("experiment_group").customer_id.nunique()
    night = d[d.band == "Night"].groupby("group")
    out = pd.DataFrame({"Assigned customers": users})
    out["GMV per customer"] = d.groupby("group").gmv.sum() / users
    out["Night orders per customer"] = night.size() / users
    out["Night conversion %"] = night.customer_id.nunique() / users * 100
    out["Margin per order"] = d.groupby("group").margin.mean()
    n = d[d.band == "Night"]
    out["Night margin after store cost"] = (n.margin - n.store_cost).groupby(n.group).mean()
    return out.rename_axis("group").reset_index()

def kpis(df):
    d = df[df.delivered]
    per_customer = d.groupby("customer_id").order_id.nunique()
    night = d.band.eq("Night")
    return {
        "Orders": len(df), "Delivered": len(d),
        "Net GMV": df[df.status.isin(["DELIVERED", "REFUNDED"])].gmv.sum(),
        "AOV": d.gmv.mean(), "Margin per order": d.margin.mean(),
        "Repeat rate %": (per_customer >= 2).mean() * 100,
        "On-time %": d.on_time.mean() * 100,
        "Night orders": night.sum(), "Night share %": night.mean() * 100,
    }

def summary(df, by):
    return pd.DataFrame([{by: k, **kpis(g)} for k, g in df.groupby(by)])

def fmt(name, v):
    if pd.isna(v):
        return "n/a"
    if name in ("Orders", "Delivered", "Night orders"):
        return f"{v:,.0f}"
    if name == "Net GMV":
        return f"₹{v / 1e6:,.2f}M"
    return f"{v:.1f}%" if "%" in name else f"₹{v:,.1f}"

def pick_row(df, by, key):
    table = summary(df, by)
    event = st.dataframe(table.round(1), hide_index=True, on_select="rerun",
                         selection_mode="single-row", key=key)
    rows = event.selection.rows
    return table.iloc[rows[0]][by] if rows else None

def main():
    st.set_page_config(page_title="Zippto Night Owl Analytics", page_icon="🌙", layout="wide")
    st.title("🌙 Zippto Night Owl Analytics")
    try:
        data = st.cache_data(load)()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    df = data
    picks = {}
    for col, label in [("city", "City"), ("band", "Hour band"),
                       ("week", "Week starting"), ("group", "Experiment group")]:
        chosen = st.sidebar.multiselect(label, sorted(data[col].unique()), placeholder="All")
        picks[col] = chosen
        if chosen:
            df = df[df[col].isin(chosen)]
    if df.empty:
        st.info("No orders match these filters. Remove one to see data.")
        st.stop()

    items = list(kpis(df).items())
    for row in (items[:5], items[5:]):
        for box, (name, value) in zip(st.columns(5), row):
            box.metric(name, fmt(name, value), border=True)

    left, right = st.columns(2)
    weekly = df.groupby(["week", "band"]).size().reset_index(name="orders")
    left.plotly_chart(px.line(weekly, x="week", y="orders", color="band",
                              color_discrete_map=COLORS, title="Weekly orders by hour band"))
    city = df[df.status.isin(["DELIVERED", "REFUNDED"])].groupby(["city", "band"], as_index=False).gmv.sum()
    right.plotly_chart(px.bar(city, x="city", y="gmv", color="band",
                              color_discrete_map=COLORS, title="Net GMV by city"))

    st.subheader("Experiment, from 28 September")
    assigned = st.cache_data(assignments)()
    if picks["city"]:
        assigned = assigned[assigned.city.isin(picks["city"])]
    if picks["group"]:
        assigned = assigned[assigned.experiment_group.isin(picks["group"])]
    st.dataframe(experiment(df, assigned).round(3), hide_index=True)
    st.caption("Margin: 22% of (GMV minus discount), plus delivery fee, minus rider and ₹7 packaging. Night margin also deducts store cost.")

    st.subheader("Drill down: city, then store, then orders")
    st.caption("Select a row to go one level deeper.")
    city_pick = pick_row(df, "city", "city_table")
    if city_pick is not None:
        in_city = df[df.city == city_pick]
        store = pick_row(in_city, "store_id", f"store_{city_pick}")
        if store is not None:
            cols = ["order_id", "time", "band", "status", "gmv", "margin", "on_time"]
            orders = in_city[in_city.store_id == store][cols]
            st.dataframe(orders.head(1000), hide_index=True)
            st.download_button("Download these orders", orders.to_csv(index=False), f"{store}.csv")

if __name__ == "__main__":
    main()
