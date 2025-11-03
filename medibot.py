from dotenv import load_dotenv
import os
import streamlit as st
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# ---------------------------------------------------
# 1️⃣ Load environment variables
# ---------------------------------------------------
load_dotenv()

DB_FAISS_PATH = "vectorstore/db_faiss"


# ---------------------------------------------------
# 2️⃣ Load FAISS Vector Store
# ---------------------------------------------------
@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


# ---------------------------------------------------
# 3️⃣ Define custom prompt template
# ---------------------------------------------------
def set_custom_prompt():
    template = """
Use the context below to answer the user's question.
If you don't know the answer, say "I don't know" — don't make one up.
Only use the provided context.

Context:
{context}

Question:
{question}

Answer directly, without small talk.
"""
    return PromptTemplate(template=template, input_variables=["context", "question"])


# ---------------------------------------------------
# 4️⃣ Load LLM from Groq
# ---------------------------------------------------
def load_llm():
    GROQ_API_KEY = os.environ.get("Qroq_Key")
    if not GROQ_API_KEY:
        st.error("❌ Missing GROQ_API_KEY in environment variables!")
        st.stop()

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        groq_api_key=GROQ_API_KEY,
    )


# ---------------------------------------------------
# 5️⃣ Streamlit app main logic
# ---------------------------------------------------
def main():
    st.title("💬 Medibot - Medical Q&A Assistant")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    user_input = st.chat_input("Ask a medical question...")

    if user_input:
        st.chat_message("user").markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        try:
            vectorstore = get_vectorstore()
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

            qa_chain = RetrievalQA.from_chain_type(
                llm=load_llm(),
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": set_custom_prompt()},
            )

            response = qa_chain.invoke({"query": user_input})
            result = response.get("result", "No answer found.")
            sources = response.get("source_documents", [])

            # Display response cleanly
            st.chat_message("assistant").markdown(result)
            st.session_state.messages.append({"role": "assistant", "content": result})

            # Expandable source section
            with st.expander("📚 Source documents"):
                for i, doc in enumerate(sources, start=1):
                    st.markdown(f"**Source {i}:** {doc.metadata.get('source', 'Unknown')}")
                    st.text(doc.page_content[:500])  # limit preview

        except Exception as e:
            st.error(f"⚠️ Error: {str(e)}")


if __name__ == "__main__":
    main()
