"""Stats: the log at a glance."""

import plotly.express as px
import streamlit as st

from ui import STATUS, STATUS_COLORS, icon
from utils.incident_logger import load_incidents

df = load_incidents()
if df.empty:
    st.markdown(f'<div class="big-empty">{icon("bar_chart")}No data yet.</div>', unsafe_allow_html=True)
    st.stop()

cols = st.columns(4)
for col, s in zip(cols, STATUS):
    sym, label, color, ic = STATUS[s]
    col.metric(f":material/{ic}: {label}", int((df["status"] == s).sum()))

names = {k: v[1] for k, v in STATUS.items()}
colors = {v[1]: v[2] for v in STATUS.values()}
d = df.assign(status=df["status"].map(names), zone=df["zone"].str.replace("_", " "))
base = dict(template="simple_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Public Sans, sans-serif", color="#4A4E55", size=13),
            margin=dict(l=0, r=0, t=36, b=0), legend=dict(title=None, orientation="h", y=-0.15),
            xaxis_title=None, yaxis_title=None, bargap=0.35)

a, b = st.columns(2, gap="large")
by_zone = d.groupby(["zone", "status"]).size().reset_index(name="n")
f1 = px.bar(by_zone, y="zone", x="n", color="status", orientation="h", title="Zones",
            color_discrete_map=colors, category_orders={"status": list(colors)})
f1.update_layout(**base)
f1.update_yaxes(categoryorder="total ascending")
f1.update_xaxes(dtick=1)
a.plotly_chart(f1, width="stretch", config={"displayModeBar": False})

top = d.groupby("plate").size().sort_values(ascending=False).head(8).reset_index(name="n")
f2 = px.bar(top, y="plate", x="n", orientation="h", title="Most seen plates", color_discrete_sequence=["#16181D"])
f2.update_layout(**base)
f2.update_yaxes(categoryorder="total ascending")
f2.update_xaxes(dtick=1)
b.plotly_chart(f2, width="stretch", config={"displayModeBar": False})

d["day"] = d["timestamp"].dt.floor("D")
tl = d.groupby(["day", "status"]).size().reset_index(name="n")
f3 = px.bar(tl, x="day", y="n", color="status", title="Over time", color_discrete_map=colors,
            category_orders={"status": list(colors)})
f3.update_layout(**{**base, "bargap": 0.7}, height=280)
f3.update_xaxes(dtick=86400000, tickformat="%d %b")
st.plotly_chart(f3, width="stretch", config={"displayModeBar": False})
