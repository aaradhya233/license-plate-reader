"""Log: every logged event, filtered with symbols."""

import streamlit as st

from ui import STATUS, icon, status_label
from utils.incident_logger import load_incidents

df = load_incidents()
if df.empty:
    st.markdown(f'<div class="big-empty">{icon("inbox")}Nothing logged yet.</div>', unsafe_allow_html=True)
    if st.button("Add demo data", icon=":material/dataset:"):
        from utils.seed_data import seed
        seed()
        st.rerun()
    st.stop()

c1, c2, c3 = st.columns([3, 3, 1.3], vertical_alignment="bottom")
q = c1.text_input("Plate", placeholder="Search plate…", icon=":material/search:", label_visibility="collapsed")
present = [s for s in STATUS if s in set(df["status"])]
picked = c2.pills("Status", present, selection_mode="multi", default=present, format_func=status_label,
                  label_visibility="collapsed")

f = df[df["status"].isin(picked or present)]
if q:
    f = f[f["plate"].str.contains(q.upper().replace(" ", ""), na=False)]

view = f.assign(status=f["status"].map(status_label), zone=f["zone"].str.replace("_", " "),
               vehicle_class=f["vehicle_class"].str.title(), notes=f["notes"].fillna(""))
view = view[["timestamp", "plate", "status", "vehicle_class", "zone", "notes"]]
colors = {status_label(k): v[2] for k, v in STATUS.items()}
styled = view.style.map(lambda s: f"color:{colors.get(s, '#16181D')};font-weight:600", subset=["status"])
st.dataframe(styled, width="stretch", hide_index=True, height=min(38 * len(view) + 40, 560), column_config={
    "timestamp": st.column_config.DatetimeColumn("Time", format="D MMM, HH:mm"),
    "plate": st.column_config.TextColumn("Plate"),
    "status": st.column_config.TextColumn("Status"),
    "vehicle_class": st.column_config.TextColumn("Vehicle"),
    "zone": st.column_config.TextColumn("Zone"),
    "notes": st.column_config.TextColumn("Note"),
})
c3.download_button("CSV", f.to_csv(index=False).encode(), "incidents.csv", "text/csv",
                   icon=":material/download:", width="stretch")
st.markdown(f'<p class="muted">{len(f)} / {len(df)}</p>', unsafe_allow_html=True)
