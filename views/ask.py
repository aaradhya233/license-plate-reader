"""Ask: plain-English questions about the log (semantic search + Llama 3.1 8B)."""

import os

import pandas as pd
import streamlit as st

from ui import icon
from rag_module.rag_pipeline import ask
from rag_module.vector_store import count

ss = st.session_state
ss.setdefault("chat", [])

AVATAR = {"user": ":material/person:", "assistant": ":material/shield:"}
SUGGEST = ["Was KA01XY9999 flagged?", "Busiest zone?", "Blocked vehicles?", "Trucks in the VIP lot?"]

if not os.getenv("HF_TOKEN"):
    st.markdown(f'<p class="muted">{icon("key_off", "#C77700")} No HF_TOKEN: common questions still work; '
                f'others show the closest log entries.</p>', unsafe_allow_html=True)

if not ss.chat:
    st.markdown(f'<div class="big-empty">{icon("forum")}Ask anything about the log '
                f'<span class="muted">({count()} entries)</span></div>', unsafe_allow_html=True)

for m in ss.chat:
    with st.chat_message(m["role"], avatar=AVATAR[m["role"]]):
        st.write(m["content"])
        if m["role"] == "assistant" and m.get("source") in ("log", "ai"):
            tag = (icon("fact_check", "#1E8E4E", True) + " counted from the log" if m["source"] == "log"
                   else icon("auto_awesome", "#5B5BD6", True) + " written by AI")
            st.markdown(f'<span class="muted">{tag}</span>', unsafe_allow_html=True)
        if m.get("found"):
            with st.expander(f"{len(m['found'])} entries", icon=":material/list_alt:"):
                st.dataframe(pd.DataFrame(m["found"]), width="stretch", hide_index=True)

pick = st.pills("Try", SUGGEST, label_visibility="collapsed", key=f"sug{len(ss.chat)}")
query = st.chat_input("Ask about the log…") or pick

if query:
    ss.chat.append({"role": "user", "content": query})
    with st.spinner("Searching…"):
        out = ask(query)
    ss.chat.append({"role": "assistant", "content": out["answer"], "found": out["retrieved_docs"],
                    "source": out.get("source")})
    st.rerun()
