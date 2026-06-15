##RAG Q&A Conversation With pdf including chat history
import streamlit as st
import os
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_community.vectorstores import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.runnables import RunnableWithMessageHistory
from dotenv import load_dotenv
from langchain_core.chat_history import BaseChatMessageHistory
load_dotenv()

os.environ['HF_API_KEY'] = os.getenv("HF_API_KEY")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

## Set up the streamlit app
st.title("Conversational RAG With PDF Uploads and Chat History")
st.title("Upload  pdf's and chat with their content")


## Input the Groq api key
api_key = st.text_input("Enter your GROQ API Key:",type="password")

## Check if Groq API Key is provided
if api_key:
    llm = ChatGroq(api_key=api_key,model="qwen/qwen3-32b")

    ## Chat interface
    session_id = st.text_input("Session ID",value="default_session")

    ##Statefully manager chat history
    if 'store' not in st.session_state:
        st.session_state.store = {}
    
    upload_files = st.file_uploader("Choose a pdf file",type="pdf",accept_multiple_files=True)

    ##Process pdf file
    if upload_files:
        documents=[]
        for upload_file in upload_files:
            temppdf = f"./temp.pdf"
            with open(temppdf,"wb") as file:
                file.write(upload_file.getvalue())
                file_name = upload_file.name
            loader = PyPDFLoader(temppdf)
            docs = loader.load()
            documents.extend(docs)
    
    ## Split and create embeddings for the documnets
        text_splitter = RecursiveCharacterTextSplitter(chunk_size = 5000,chunk_overlap = 500)
        splits = text_splitter.split_documents(documents)
        vectore_store = Chroma.from_documents(documents=splits,embedding=embeddings)
        retriever = vectore_store.as_retriever()

        contextualized_q_system_prompt = (
            "Given a chat history and the latest user question"
            "which might reference context in the chat history"
            "formulate a standalone question which can be understood"
            "without the chat history. Do Not answer the question, "
            "just reformulate it if needed and otherwise return as it is."
        )

        contextualized_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",contextualized_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human","{input}"),
            ]
        )

    #This code creates a retriever that doesn’t just look at the current question, but also uses past conversation history to make the search smarter and more accurate.
        history_aware_retreiver = create_history_aware_retriever(llm,retriever,contextualized_q_prompt)

        ##Answer question

        system_prompt = (
            "You are a assistant for question-answering task"
            "Use the following pieces of retreived context to answer"
            "the question. If you don't the answer, say that you"
            "don't know. Use three sentences maxmimum and keep the"
            "answer concise."
            "\n\n"
            "{context}"
        )

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human","{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm,qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retreiver,question_answer_chain)


        def get_session_history(session:str)->BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
            return st.session_state.store[session_id]
        
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        user_input = st.text_input("Your question")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input":user_input},
                config={
                    "configurable": {"session_id":session_id}
                    ##constructs a key abc123 in the store. 
                },
            )
            st.write(st.session_state.store)
            st.write("Assistant:",response['answer'])
            st.write("Chat History:", session_history.messages)
else:
    st.warning("Please enter the GROQ api key")

    
