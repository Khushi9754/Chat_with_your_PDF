from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from dotenv import load_dotenv
import streamlit as st
import uuid
import os

load_dotenv()
st.title("Chat with your pdf")

api_key = st.text_input("Enter your OpenAI aPI key",type="password")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    
if "vec_store" not in st.session_state:
    st.session_state.vec_store = None

upload_pdf = st.file_uploader("Upload your pdf",type="pdf")

if not upload_pdf:
    st.info("Please upload a pdf")
    st.stop()
    
if st.session_state.vec_store is None:

    with open(upload_pdf.name, "wb") as my_pdf:
        my_pdf.write(upload_pdf.read())

    loader = PyPDFLoader(upload_pdf.name)
    docs = loader.load()
    #total_chars = sum(len(doc.page_content) for doc in docs)

    #print("Total characters in PDF:", total_chars)

    split = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 200
    )

    text_op = split.split_documents(docs)
    st.write("Total chunks:", len(text_op))
#chunks = 32613 - 500 / 300

    embedding = OpenAIEmbeddings(api_key=api_key)

    st.session_state.vec_store = FAISS.from_documents(
        documents = text_op,
        embedding = embedding
    )

retriever = st.session_state.vec_store.as_retriever(
    search_type = "similarity",
    search_kwargs = {'k':3}
    )

prompt = ChatPromptTemplate.from_messages([
    ("system","You are a helpful assistant. Use chat history and context to answer."
),
    
    MessagesPlaceholder(variable_name="chat_history"),
    
    ("human","Context:\n{context}\n\nQuestion:{question}")
    ])

model = ChatOpenAI(model="gpt-4.1-mini",api_key=api_key)

output_str = StrOutputParser()

chain = prompt | model | output_str

if "store" not in st.session_state:
    st.session_state.store = {}

def get_session_history(session_id):
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]
            
chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history"
    )
    
question = st.text_input("Ask your doubts:")
        
if st.button("Ask me friend"):
    if not question:
        st.warning("please enter a question")
    else:
        docs = retriever.invoke(question)
        
        context = "\n\n".join([doc.page_content for doc in docs])

        response = chain_with_history.invoke(
            {
            "context":context,
            "question":question
            },
                config={"configurable":{"session_id":st.session_state.session_id}}
            )

        st.write(response)
        #print("AI:",response)
