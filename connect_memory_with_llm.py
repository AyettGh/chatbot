from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
#step1:stepup LLM 
HUGGINGFACEHUB_API_TOKEN=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
Huggingface_repo_id="sentence-transformers/all-MiniLM-L6-v2"
def load_llm(huggingface_repo_id):
    llm=HuggingFaceEndpoint(
        repo_id=Huggingface_repo_id,
        temperature=0.5,
        model_kwargs={"token":HUGGINGFACEHUB_API_TOKEN,
                      "max_length":"512"}
    )
    return llm
#step2: Connect llm with faiss and create chain
DB_FAISS_PATH="vectorstore/db_faiss"
Custom_prompt_template = """  
Use the pieces of information provided in the context to answer user's question.  
If you don't know the answer, just say that you don't know, don't try to make up an answer.  
Don't provide anything out of the given context  

Context: {context}  
Question: {question}  

Start the answer directly. No small talk please.  
"""
def set_custom_prompt(custom_prompt_template):
    prompt=PromptTemplate(template=Custom_prompt_template,input_variables=["context","question"])
    return prompt
#load db
embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db=FAISS.load_local(DB_FAISS_PATH,embedding_model,allow_dangerous_deserialization=True)

#CReate QA chain
qa_chain=RetrievalQA.from_chain_type(
    llm=load_llm(Huggingface_repo_id),
    chain_type="stuff",
    retrive=db.as_retriever(search_kwargs={'k':3}),
    return_source_document=True,
    chain_type_kwargs={'prompt':set_custom_prompt(Custom_prompt_template)},
)

#Now invoke with a single query

user_query=input("write query here:")
response=qa_chain.invoke({'query':user_query})
print('result: ',response['result'])
print("source document: ",response["source_documents"])