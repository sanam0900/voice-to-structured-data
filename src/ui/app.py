from __future__ import annotations

import json
import os
from pathlib import Path

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Voice-to-Structured-Data",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ Voice-to-Structured-Data Pipeline")
st.caption("Upload audio → Whisper transcribes → LangChain extracts → Qdrant stores & searches")

# ── Sidebar health check ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("System Status")
    try:
        r = requests.get(f"{API}/health", timeout=3)
        data = r.json()
        st.success(f"API online · {data['recordings']} recordings stored")
    except Exception:
        st.error("API offline — start the backend first:\n`uvicorn src.api.main:app --reload`")

    st.divider()
    st.markdown("**Audio types**")
    st.markdown("- `meeting` — action items, decisions\n- `lecture` — concepts, takeaways\n- `interview` — themes, quotes\n- `voice_note` — key points, todos")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_upload, tab_search, tab_library = st.tabs(["Upload & Transcribe", "Semantic Search", "Library"])

# ─── Upload tab ──────────────────────────────────────────────────────────────
with tab_upload:
    st.subheader("Upload an audio file")
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded = st.file_uploader(
            "Choose an audio file",
            type=["mp3", "wav", "m4a", "ogg", "flac", "webm"],
        )
    with col2:
        audio_type = st.selectbox(
            "Audio type",
            ["meeting", "lecture", "interview", "voice_note"],
            format_func=lambda x: x.replace("_", " ").title(),
        )

    if uploaded and st.button("Transcribe & Extract", type="primary"):
        with st.spinner("Transcribing with Whisper…"):
            try:
                resp = requests.post(
                    f"{API}/transcribe",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    data={"audio_type": audio_type},
                    timeout=300,
                )
                resp.raise_for_status()
                result = resp.json()
            except requests.HTTPError as e:
                st.error(f"API error {e.response.status_code}: {e.response.text}")
                st.stop()
            except Exception as e:
                st.error(f"Request failed: {e}")
                st.stop()

        st.success(f"Done! Stored as `{result['doc_id'][:8]}…` · {result['duration']:.1f}s · {result['language'].upper()}")

        col_t, col_s = st.columns(2)
        with col_t:
            st.subheader("Transcript")
            st.text_area("", result["transcript"], height=300, label_visibility="collapsed")
        with col_s:
            st.subheader("Extracted Data")
            st.json(result["structured"])

        with st.expander("Summary"):
            st.write(result["summary"])

        st.download_button(
            "Download JSON",
            data=json.dumps(result, indent=2),
            file_name=f"{Path(uploaded.name).stem}_extracted.json",
            mime="application/json",
        )

# ─── Search tab ───────────────────────────────────────────────────────────────
with tab_search:
    st.subheader("Semantic Search")
    st.caption("Search across all past recordings using natural language.")

    col_q, col_f, col_n = st.columns([4, 2, 1])
    with col_q:
        query = st.text_input("Search query", placeholder="e.g. 'action items about deployment'")
    with col_f:
        filter_type = st.selectbox(
            "Filter by type",
            ["All", "meeting", "lecture", "interview", "voice_note"],
            format_func=lambda x: x.replace("_", " ").title() if x != "All" else "All types",
        )
    with col_n:
        top_k = st.number_input("Top K", min_value=1, max_value=20, value=5)

    if query and st.button("Search", type="primary"):
        with st.spinner("Searching…"):
            try:
                resp = requests.post(
                    f"{API}/search",
                    json={
                        "query": query,
                        "limit": top_k,
                        "audio_type": None if filter_type == "All" else filter_type,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                results = resp.json()
            except Exception as e:
                st.error(f"Search failed: {e}")
                st.stop()

        hits = results["hits"]
        if not hits:
            st.info("No results found.")
        else:
            st.markdown(f"**{len(hits)} result(s)** for: *{query}*")
            for hit in hits:
                with st.expander(
                    f"[{hit['audio_type'].upper()}] {hit['filename']} — score {hit['score']:.3f}"
                ):
                    st.markdown(f"**Summary:** {hit['summary']}")
                    st.markdown(f"Duration: {hit['duration']:.1f}s · Language: {hit['language'].upper()}")
                    st.json(hit["structured"])
                    if st.button(f"Export {hit['doc_id'][:8]}", key=f"export_{hit['doc_id']}"):
                        exp = requests.get(f"{API}/export/{hit['doc_id']}").json()
                        st.download_button(
                            "Download JSON",
                            data=json.dumps(exp, indent=2),
                            file_name=f"{hit['filename']}_export.json",
                            mime="application/json",
                            key=f"dl_{hit['doc_id']}",
                        )

# ─── Library tab ──────────────────────────────────────────────────────────────
with tab_library:
    st.subheader("All Recordings")

    col_lf, col_ll = st.columns([2, 1])
    with col_lf:
        lib_filter = st.selectbox(
            "Filter",
            ["All", "meeting", "lecture", "interview", "voice_note"],
            format_func=lambda x: x.replace("_", " ").title() if x != "All" else "All types",
            key="lib_filter",
        )
    with col_ll:
        lib_limit = st.number_input("Max results", min_value=5, max_value=200, value=50, key="lib_limit")

    if st.button("Load Library"):
        params: dict = {"limit": lib_limit}
        if lib_filter != "All":
            params["audio_type"] = lib_filter
        try:
            resp = requests.get(f"{API}/recordings", params=params, timeout=15)
            resp.raise_for_status()
            recordings = resp.json()
        except Exception as e:
            st.error(f"Failed to load library: {e}")
            st.stop()

        if not recordings:
            st.info("No recordings yet. Upload some audio files first.")
        else:
            st.markdown(f"**{len(recordings)} recording(s)**")
            for rec in recordings:
                with st.expander(f"[{rec['audio_type'].upper()}] {rec['filename']} — {rec['duration']:.1f}s"):
                    st.markdown(f"**Summary:** {rec['summary']}")
                    st.json(rec["structured"])
                    if st.button(f"Delete {rec['doc_id'][:8]}", key=f"del_{rec['doc_id']}"):
                        requests.delete(f"{API}/recordings/{rec['doc_id']}")
                        st.rerun()


def main():
    pass
