import streamlit as st
from PyPDF2 import PdfFileReader, PdfFileWriter, PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

OPENAI_API_KEY = "your-open-api-key"

# Upload pdf file
st.header("My First Chatbot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking que", type="pdf")

# Extract the text
if file is not None:
    pdf_reader = PdfReader(file)
    text = ''
    for page in pdf_reader.pages:
        text += page.extract_text()
        # st.write(text)

# Break it into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n"],
        chunk_size=10,
        chunk_overlap=5,
        length_function=len
    )

    chunks = text_splitter.split_text(text)
    # st.write(chunks)

# Generating Embeddings
    embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

# Creating Vector Store - FAISS
    vector_store = FAISS.from_texts(chunks, embeddings)

# Get user question
    user_question = st.text_input("Enter your question here")

# do similarity search
    match = vector_store.similarity_search(user_question)
    # st.write(match)

