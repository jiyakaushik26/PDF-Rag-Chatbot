from load import load_pdf
from split import split_text
from embed import build_vector_store


def ask(store, question, k=3):
    results = store.similarity_search(question, k=k)

    context = ""

    for r in results:
       context += r.page_content + "\n\n"

    return context


if __name__ == "__main__":

    text = load_pdf("samplePDF/Internship_Policy.pdf")

    chunks = split_text(text)

    store = build_vector_store(chunks)

    question = input("Ask a question: ")

    context = ask(store, question)

    print(context)