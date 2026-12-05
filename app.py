
import streamlit as st
import requests


# Page configuration
st.set_page_config(
    page_title="CampusHelp AI",
    page_icon="🎓"
)


# Application title
st.title("🎓 CampusHelp AI")

st.write(
    "Ask questions about your college handbook "
    "and get answers using AI."
)


# Backend URL
BACKEND_URL = "http://127.0.0.1:8000/ask"


# Search mode selection
search_mode = st.selectbox(
    "Select Search Method",
    [
        "keyword",
        "semantic",
        "hybrid",
        "none"
    ]
)


# User question
query = st.text_input(
    "Enter your question:"
)


# Ask button
if st.button("Ask"):

    if not query.strip():

        st.warning("Please enter a question.")

    else:

        # Prepare request data
        data = {
            "query": query,
            "search_mode": search_mode
        }

        try:

            with st.spinner("Generating answer..."):

                # Send request to FastAPI
                response = requests.post(
                    BACKEND_URL,
                    json=data,
                    timeout=120
                )

                # Check for backend errors
                if response.status_code != 200:
                    st.error("Backend Error")
                    st.code(response.text)
                    st.stop()

                result = response.json()

            # Display answer
            st.subheader("Answer")

            st.write(result["answer"])

            # Display retrieved sources
            with st.expander("View Retrieved Sources"):

                sources = result["sources"]

                if sources:

                    for source in sources:

                        st.write(
                            f"**Chunk ID:** {source['id']}"
                        )

                        st.write(source["text"])

                        st.divider()

                else:

                    st.info(
                        "No sources retrieved. "
                        "RAG was not used."
                    )

        except requests.exceptions.RequestException as e:

            st.error(
                f"Could not connect to backend: {e}"
            )
