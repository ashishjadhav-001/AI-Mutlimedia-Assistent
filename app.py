import streamlit as st
import tempfile

from parser import (
    extract_text_from_pdf,
    extract_images_from_pdf
)

from embeddings import (
    prepare_documents,
    create_embeddings,
    build_faiss_index,
    search_documents
)

from rag import generate_rag_response


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Multimedia RAG Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Multimedia RAG Assistant")


# =====================================================
# SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "index" not in st.session_state:
    st.session_state.index = None

if "metadata" not in st.session_state:
    st.session_state.metadata = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("📁 PDF Information")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if st.session_state.pdf_name:

        st.write("### Loaded PDF")

        st.info(
            st.session_state.pdf_name
        )

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.rerun()


# =====================================================
# PDF PROCESSING
# =====================================================

if uploaded_file:

    if (
        st.session_state.pdf_name
        != uploaded_file.name
    ):

        with st.spinner(
            "Processing PDF..."
        ):

            temp_pdf = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            )

            temp_pdf.write(
                uploaded_file.read()
            )

            temp_pdf.close()

            pdf_path = temp_pdf.name

            # -----------------------------------------
            # Extract Text
            # -----------------------------------------

            text = extract_text_from_pdf(
                pdf_path
            )

            # -----------------------------------------
            # Extract Images
            # -----------------------------------------

            image_paths = extract_images_from_pdf(
                pdf_path
            )

            # -----------------------------------------
            # Prepare Documents
            # -----------------------------------------

            documents, metadata = (
                prepare_documents(
                    text,
                    image_paths
                )
            )

            # -----------------------------------------
            # Create Embeddings
            # -----------------------------------------

            embeddings = create_embeddings(
                documents
            )

            # -----------------------------------------
            # Build FAISS Index
            # -----------------------------------------

            index = build_faiss_index(
                embeddings
            )

            # -----------------------------------------
            # Save Session State
            # -----------------------------------------

            st.session_state.index = index

            st.session_state.metadata = metadata

            st.session_state.pdf_name = (
                uploaded_file.name
            )

            st.session_state.messages = []

        st.success(
            "PDF processed successfully!"
        )


# =====================================================
# DISPLAY CHAT HISTORY
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        if message["type"] == "image":

            st.image(
                message["content"],
                use_container_width=True
            )

        else:

            st.markdown(
                message["content"]
            )


# =====================================================
# CHAT INPUT
# =====================================================

if st.session_state.index is not None:

    query = st.chat_input(
        "Ask a question about the PDF..."
    )

    if query:

        # -----------------------------------------
        # EXIT COMMAND
        # -----------------------------------------

        if query.lower() == "exit":

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "type": "text",
                    "content": "Session ended. Upload another PDF to continue."
                }
            )

            st.rerun()

        # -----------------------------------------
        # USER MESSAGE
        # -----------------------------------------

        st.session_state.messages.append(
            {
                "role": "user",
                "type": "text",
                "content": query
            }
        )

        with st.chat_message(
            "user"
        ):
            st.markdown(
                query
            )

        # -----------------------------------------
        # SEARCH DOCUMENTS
        # -----------------------------------------

        retrieved_docs = search_documents(
            query=query,
            index=st.session_state.index,
            metadata=st.session_state.metadata,
            top_k=5
        )

        image_found = False

        # -----------------------------------------
        # IMAGE RETRIEVAL
        # -----------------------------------------

        for doc in retrieved_docs:

            if doc["type"] == "image":

                image_found = True

                image_path = doc["image_path"]

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "type": "image",
                        "content": image_path
                    }
                )

                with st.chat_message(
                    "assistant"
                ):

                    st.image(
                        image_path,
                        use_container_width=True
                    )

                break

        # -----------------------------------------
        # TEXT RESPONSE
        # -----------------------------------------

        if not image_found:

            with st.spinner(
                "Generating answer..."
            ):

                response = generate_rag_response(
                    query,
                    retrieved_docs
                )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "type": "text",
                    "content": response
                }
            )

            with st.chat_message(
                "assistant"
            ):

                st.markdown(
                    response
                )

else:

    st.info(
        "Please upload a PDF to begin."
    )