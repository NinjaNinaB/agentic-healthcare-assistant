import pandas as pd
import streamlit as st
from agent import build_agent, run_agent

st.set_page_config(page_title="Agentic Healthcare Assistant", layout="wide")
st.title("🏥 Agentic Healthcare Assistant")

if "agent" not in st.session_state:
    st.session_state.agent = build_agent()
    st.session_state.chat_history = []
    st.session_state.tool_logs = []

tab_chat, tab_appts, tab_patients, tab_logs = st.tabs(
    ["💬 Assistant", "📅 Appointments", "🗂 Patient Registry", "🧠 Agent Logs"]
)

with tab_chat:
    for role, text in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(text)
    user_msg = st.chat_input("Ask me to look up, summarize, book, note, or search...")
    if user_msg:
        st.session_state.chat_history.append(("user", user_msg))
        with st.chat_message("user"):
            st.write(user_msg)
        with st.chat_message("assistant"):
            with st.spinner("Agent planning and working..."):
                answer, log = run_agent(st.session_state.agent, user_msg)
            st.write(answer)
        st.session_state.chat_history.append(("assistant", answer))
        st.session_state.tool_logs.extend(log)

with tab_appts:
    st.subheader("Booked appointments")
    try:
        st.dataframe(pd.read_csv("data/appointments.csv"))
    except FileNotFoundError:
        st.info("No appointments booked yet.")

with tab_patients:
    st.subheader("Patient registry (records.xlsx)")
    st.dataframe(pd.read_excel("data/records.xlsx"))

with tab_logs:
    st.subheader("Agent tool-call trace")
    if st.session_state.tool_logs:
        for entry in st.session_state.tool_logs:
            st.code(entry)
    else:
        st.info("No tool calls yet. Ask the assistant something first.")