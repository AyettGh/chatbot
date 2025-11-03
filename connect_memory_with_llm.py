from dotenv import load_dotenv
load_dotenv()
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq  
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

# Step 1: Setup LLM 
GROQ_API_KEY = os.environ.get("Qroq_Key")  

def load_llm():
    llm = ChatGroq(
        model="llama-3.1-8b-instant", 
        temperature=0.5,
        groq_api_key=GROQ_API_KEY
    )
    return llm

# Step 2: Connect llm with faiss and create chain
DB_FAISS_PATH = "vectorstore/db_faiss"

Custom_prompt_template = """  
Use the pieces of information provided in the context to answer user's question.  
If you don't know the answer, just say that you don't know, don't try to make up an answer.  
Don't provide anything out of the given context  

Context: {context}  
Question: {question}  

Start the answer directly. No small talk please.  
"""

def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt

# Load db
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# Create QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(),
    chain_type="stuff",
    retriever=db.as_retriever(),
    return_source_documents=True,
    chain_type_kwargs={'prompt': set_custom_prompt(Custom_prompt_template)},
)

# Now invoke with a single query
user_query = input("Write query here: ")
response = qa_chain.invoke({'query': user_query})
print('Result:', response['result'])
print("Source documents:", response["source_documents"])