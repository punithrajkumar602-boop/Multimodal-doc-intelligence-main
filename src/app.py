"""
Streamlit frontend for the Multi-Modal Document Intelligence pipeline.
Upload a PDF (text, scanned, or table-heavy) and ask questions across
all content types, plus ask direct questions about embedded charts/images.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from src.rag_pipeline import MultiModalRAGPipeline
from src.vision_qa import ask_image_question

st.set_page_config(page_title="Multi-Modal Document Intelligence", layout="wide")
st.title("📄 Multi-Modal Document Intelligence")
st.caption("Handles text, scanned pages (OCR), tables, and charts/images in one PDF pipeline.")

uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_pdf:
    if "pipeline" not in st.session_state or st.session_state.get("pdf_name") != uploaded_pdf.name:
        with open("temp_uploaded.pdf", "wb") as f:
            f.write(uploaded_pdf.read())

        with st.spinner("Parsing PDF (text extraction, OCR, table detection)..."):
            st.session_state.pipeline = MultiModalRAGPipeline("temp_uploaded.pdf")
            st.session_state.pdf_name = uploaded_pdf.name

    pipeline = st.session_state.pipeline
    parsed = pipeline.parsed

    col1, col2, col3 = st.columns(3)
    col1.metric("Text pages", len(parsed["text_pages"]))
    col2.metric("Scanned pages (OCR'd)", len(parsed["scanned_pages"]))
    col3.metric("Embedded images", len(parsed["page_images"]))

    tab1, tab2 = st.tabs(["💬 Ask about document content", "🖼️ Ask about a specific image/chart"])

    with tab1:
        question = st.text_input("Ask a question about the document (text, scanned pages, or tables)")
        if st.button("Get Answer", type="primary"):
            with st.spinner("Retrieving and answering..."):
                result = pipeline.query(question)
            st.markdown(f"**Answer:** {result['answer']}")
            with st.expander("Sources used"):
                for s in result["sources"]:
                    st.text(f"Page {s['page_num']} ({s['source_type']})")

    with tab2:
        images = pipeline.get_page_images()
        if not images:
            st.info("No embedded images/charts were found in this PDF.")
        else:
            image_labels = [f"Page {img['page_num']}, Image {img['image_index']}" for img in images]
            selected_idx = st.selectbox("Select an image to ask about", range(len(images)), format_func=lambda i: image_labels[i])
            selected_image = images[selected_idx]

            st.image(selected_image["image_bytes"], caption=image_labels[selected_idx], width=400)

            image_question = st.text_input("Ask a question about this image", value="What does this chart/image show?")
            if st.button("Ask Vision Model", type="primary"):
                with st.spinner("Analyzing image..."):
                    result = ask_image_question(
                        selected_image["image_bytes"], image_question, selected_image.get("ext", "png")
                    )
                st.markdown(f"**Answer:** {result['answer']}")
                if not result["success"]:
                    st.warning("Vision model call failed -- see message above for details.")

else:
    st.info("👆 Upload a PDF to get started. Works with regular text PDFs, scanned/image-only "
             "PDFs, and PDFs containing tables or charts.")
