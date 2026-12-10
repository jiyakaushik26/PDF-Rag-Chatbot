
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from load import load_pdf
from split import split_text
from embed import build_vector_store
from retrieve import ask as retrieve

load_dotenv()

llm = ChatOllama(model="gemma3:1b")


def ask(question, context):
    prompt = f"""
    Answer from the context only.

    Context:
    {context}

    Question:
    {question}
    """

    answer = llm.invoke(prompt)
    return answer.content


if __name__ == "__main__":
    text = load_pdf("samplePDF/Internship_Policy.pdf")
    chunks = split_text(text)
    store = build_vector_store(chunks)

    print("Chat with your PDF (type exit to quit)")

    while True:
        question = input("Question: ")

        if question.lower() == "exit":
            break

        context = retrieve(store, question)
        print("Answer:", ask(question, context))
