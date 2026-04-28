from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
#from langchain.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="nvidia/nv-embed-v1"
)

#embeddings = HuggingFaceEmbeddings(
#    model_name="sentence-transformers/all-MiniLM-L6-v2"
#)


def build_vector_db(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    docs = splitter.create_documents([text])

    db = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory="./vectordb"
    )

    return db


def retrieve_context(query):

    db = Chroma(
        persist_directory="./vectordb",
        embedding_function=embeddings
    )

    docs = db.similarity_search(query, k=3)

    return "\n".join([d.page_content for d in docs])