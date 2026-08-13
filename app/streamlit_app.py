"""Minimal Streamlit UI for the RAG API."""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Q&A", page_icon="📚")
st.title("📚 RAG Q&A System")
st.caption("Ask questions grounded in your ingested documents.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 10, 4)
    st.markdown(f"API: `{API_URL}`")

question = st.text_input("Your question", placeholder="What is retrieval-augmented generation?")

if st.button("Ask", type="primary") and question:
    with st.spinner("Thinking..."):
        try:
            resp = requests.post(
                f"{API_URL}/query",
                json={"question": question, "top_k": top_k},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
        else:
            st.subheader("Answer")
            st.write(data["answer"])
            st.subheader("Sources")
            for ctx in data["contexts"]:
                with st.expander(f"{ctx['source']} (score {ctx['score']})"):
                    st.write(ctx["text"])

            metrics = data.get("metrics")
            if metrics:
                st.subheader("Metrics")
                col1, col2, col3 = st.columns(3)
                col1.metric("Total latency (ms)", f"{metrics['total_ms']:.0f}")
                col2.metric("Total tokens", metrics["total_tokens"])
                col3.metric("Est. cost (USD)", f"{metrics['estimated_cost_usd']:.6f}")
