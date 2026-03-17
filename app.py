from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import streamlit as st
from PyPDF2 import PdfReader

from summarizer import SummaryResult, abstractive_summary, extractive_summary


APP_TITLE = "AI Notes Summarizer"


def set_theme() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📝",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Streamlit doesn't expose full HTML control, but custom CSS gets us close to the reference look.
    st.markdown(
        """
        <style>
          /* App background */
          .stApp {
            background:
              radial-gradient(1200px 800px at 20% 10%, rgba(111, 66, 193, 0.22), transparent 55%),
              radial-gradient(900px 600px at 80% 20%, rgba(0, 214, 255, 0.16), transparent 55%),
              radial-gradient(900px 600px at 30% 80%, rgba(0, 214, 255, 0.10), transparent 55%),
              linear-gradient(180deg, #07080d 0%, #070812 45%, #050610 100%);
            color: #e7e9ff;
          }

          /* Hide Streamlit chrome */
          #MainMenu {visibility: hidden;}
          footer {visibility: hidden;}
          header {visibility: hidden;}

          /* Typography */
          h1, h2, h3, h4 { letter-spacing: -0.02em; }

          /* Glass card */
          .glass {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 10px 30px rgba(0,0,0,0.35);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-radius: 18px;
            padding: 18px 18px;
          }

          .hero-title {
            font-size: 56px;
            font-weight: 800;
            line-height: 1.05;
            margin-bottom: 6px;
            background: linear-gradient(90deg, #67e8f9 0%, #a78bfa 45%, #f472b6 100%);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
          }

          .hero-subtitle {
            color: rgba(231,233,255,0.78);
            font-size: 15px;
            margin-top: 2px;
            margin-bottom: 0px;
          }

          .pill {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            border: 1px solid rgba(103,232,249,0.28);
            background: rgba(103,232,249,0.08);
            color: rgba(231,233,255,0.92);
            font-size: 12px;
            margin-right: 8px;
          }

          .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-top: 14px;
          }
          @media (max-width: 1100px) {
            .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
          }

          .metric-card {
            background: rgba(255,255,255,0.035);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 14px 14px;
          }
          .metric-value {
            font-size: 26px;
            font-weight: 800;
            color: #67e8f9;
            margin-bottom: 2px;
          }
          .metric-label {
            font-size: 12px;
            color: rgba(231,233,255,0.70);
          }

          /* Inputs */
          textarea, .stTextArea textarea {
            background: rgba(255,255,255,0.03) !important;
            border: 1px solid rgba(255,255,255,0.10) !important;
            border-radius: 14px !important;
            color: #e7e9ff !important;
          }

          .stFileUploader, .stSelectbox, .stSlider {
            background: rgba(255,255,255,0.00);
          }

          /* Buttons */
          div.stButton > button, div.stDownloadButton > button {
            border-radius: 999px !important;
            border: 1px solid rgba(103,232,249,0.35) !important;
            background: rgba(103,232,249,0.10) !important;
            color: #e7e9ff !important;
            padding: 10px 16px !important;
          }
          div.stButton > button:hover, div.stDownloadButton > button:hover {
            border-color: rgba(167,139,250,0.55) !important;
            background: rgba(167,139,250,0.12) !important;
          }

          /* Sidebar */
          section[data-testid="stSidebar"] {
            background: rgba(255,255,255,0.02);
            border-right: 1px solid rgba(255,255,255,0.06);
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def pdf_to_text(file_bytes: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as e:
        raise ValueError("Invalid PDF file. Please upload a valid PDF.") from e

    texts = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        if t.strip():
            texts.append(t)

    text = "\n\n".join(texts).strip()
    if not text:
        raise ValueError("No extractable text found in the PDF (it may be scanned images).")
    return text


def render_header() -> None:
    st.markdown(
        f"""
        <div class="glass">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;">
            <div>
              <div class="hero-title">{APP_TITLE}</div>
              <p class="hero-subtitle">Paste notes or upload a PDF — get a clean summary in seconds.</p>
              <div style="margin-top:10px;">
                <span class="pill">NLTK Extractive</span>
                <span class="pill">PDF → Text (PyPDF2)</span>
                <span class="pill">Download Summary</span>
              </div>
            </div>
            <div style="min-width:260px; text-align:right; color: rgba(231,233,255,0.7); font-size: 12px;">
              <div style="margin-bottom:6px;">Tip: For best results, use clear sentences and headings.</div>
              <div style="height:10px;"></div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(result: Optional[SummaryResult]) -> None:
    if not result:
        st.markdown(
            """
            <div class="metric-grid">
              <div class="metric-card"><div class="metric-value">—</div><div class="metric-label">Input words</div></div>
              <div class="metric-card"><div class="metric-value">—</div><div class="metric-label">Input sentences</div></div>
              <div class="metric-card"><div class="metric-value">—</div><div class="metric-label">Summary sentences</div></div>
              <div class="metric-card"><div class="metric-value">—</div><div class="metric-label">Mode</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f"""
        <div class="metric-grid">
          <div class="metric-card"><div class="metric-value">{result.input_word_count}</div><div class="metric-label">Input words</div></div>
          <div class="metric-card"><div class="metric-value">{result.input_sentence_count}</div><div class="metric-label">Input sentences</div></div>
          <div class="metric-card"><div class="metric-value">{result.sentence_count}</div><div class="metric-label">Summary sentences</div></div>
          <div class="metric-card"><div class="metric-value">Extractive</div><div class="metric-label">Mode</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    set_theme()
    render_header()
    st.write("")

    if "last_summary_text" not in st.session_state:
        st.session_state.last_summary_text = ""

    # Transformers is optional; keep the base app lightweight.
    try:
        import transformers  # noqa: F401

        has_transformers = True
    except Exception:
        has_transformers = False

    with st.sidebar:
        st.markdown("### Settings")
        mode_options = ["Extractive (NLTK)"]
        if has_transformers:
            mode_options.append("Abstractive (Transformers)")
        mode = st.radio(
            "Summarization type",
            options=mode_options,
            index=0,
        )
        summary_len = st.slider("Summary length (sentences)", min_value=1, max_value=12, value=5, step=1)
        if has_transformers:
            st.caption("Abstractive mode may take longer on first run (model download).")
        else:
            st.caption("Tip: Install `transformers` + `torch` to unlock abstractive mode.")

    col_left, col_right = st.columns([1.05, 0.95], gap="large")

    with col_left:
        st.markdown("### Input")
        input_type = st.segmented_control("Choose input type", options=["Paste text", "Upload PDF"], default="Paste text")

        text_input = ""
        if input_type == "Upload PDF":
            uploaded = st.file_uploader("Upload a PDF", type=["pdf"], accept_multiple_files=False)
            if uploaded is not None:
                try:
                    with st.spinner("Extracting text from PDF..."):
                        text_input = pdf_to_text(uploaded.getvalue())
                    st.success("PDF text extracted.")
                except Exception as e:
                    st.error(str(e))
        else:
            text_input = st.text_area(
                "Paste your notes here",
                height=280,
                placeholder="Paste meeting notes, lecture notes, or any long text...",
            )

        st.markdown("### Summarize")
        run = st.button("Generate Summary", type="primary", use_container_width=True)

    with col_right:
        st.markdown("### Output")

        result: Optional[SummaryResult] = None
        output_text = ""

        if run:
            if not (text_input or "").strip():
                st.error("Please provide some text (paste text or upload a PDF).")
            else:
                try:
                    if mode.startswith("Extractive"):
                        with st.spinner("Scoring sentences and building summary..."):
                            result = extractive_summary(text_input, max_sentences=summary_len)
                            output_text = result.summary
                    else:
                        with st.spinner("Generating abstractive summary..."):
                            output_text = abstractive_summary(text_input)
                            # Reuse metrics from extractive tokenization for a consistent UX.
                            result = extractive_summary(text_input, max_sentences=min(summary_len, 12))

                    st.session_state.last_summary_text = output_text
                except Exception as e:
                    st.error(str(e))

        render_metrics(result)
        st.write("")

        summary_to_show = st.session_state.last_summary_text or ""
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        if summary_to_show:
            st.text_area("Summary", value=summary_to_show, height=260, label_visibility="collapsed")
        else:
            st.caption("Your summary will appear here.")
        st.markdown("</div>", unsafe_allow_html=True)

        if summary_to_show:
            filename = f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            st.download_button(
                label="Download Summary (.txt)",
                data=summary_to_show.encode("utf-8"),
                file_name=filename,
                mime="text/plain",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()

