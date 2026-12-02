"""FreightGrid - Multiple Networks. One Optimized Delivery System.

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="FreightGrid", page_icon="🚚", layout="wide")

from integration.ui import render_app  # noqa: E402  (after set_page_config)

render_app()
