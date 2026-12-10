
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

from load import load_pdf
from split import split_text

load_dotenv()


def build_vector_store(chunks, batch_size=60):

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    vector_store = InMemoryVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_store


if __name__ == "__main__":

    text = load_pdf("samplePDF/Internship_Policy.pdf")

    chunks = split_text(text)

    store = build_vector_store(chunks)

    print(store)
