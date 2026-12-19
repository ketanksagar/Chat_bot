"""
Week 6 - Your own ChatGPT that answers questions from your own documents

  1. LOAD- read every document in the data/ folder (PDF, txt, md)
  2. SPLIT- cut the text into small overlapping chunks
  3. EMBED- turn each chunk into a vector of numbers with OpenAI embeddings
  4. STORE- keep the vectors in a Chroma vector database
  5. RETRIEVE- for each question, find the chunks whose vectors are closest to the question
  6. ANSWER- give those chunks plus the question to ChatGPT and print its answer

Setup: put OpenAI API key in constants.py
       pip install -r requirements.txt, 
       then put OpenAI API key in constants.py

Usage:
    python chatgpt.py "what is a word embedding?" --(answers one question, then keeps chatting)
    python chatgpt.py --(asks you for questions)
Type quit, q or exit to stop.

"""

import os
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_FOLDER = "data"          # Documents are placed here
PERSIST_FOLDER = "persist"    # where the vector database is saved when PERSIST = True

# Enable to save to disk & reuse the index (for repeated queries on the same data).
# If you change the documents in data/, delete the persist/ folder first.
PERSIST = False

CHUNK_SIZE = 1000 # characters per chunk
CHUNK_OVERLAP = 150 # characters shared by neighbouring chunks
TOP_K = 4 # how many chunks are given to ChatGPT for each question

CONDENSE_PROMPT = ChatPromptTemplate.from_template(
    "Given the conversation so far and a follow-up question, rewrite the follow-up "
    "question so that it can be understood on its own. If it already can, return it "
    "unchanged. Return only the question.\n\n"
    "Conversation:\n{history}\n\nFollow-up question: {question}\n\nStandalone question:"
)

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    "You answer questions about the user's own documents. Use only the context below. "
    "If the answer is not in the context, say that you could not find it in the "
    "documents. Keep the answer clear and short.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)


def load_api_key():
    """Read the OpenAI API key from constants.py."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    try:
        import constants
    except ImportError:
        sys.exit("constants.py not found: create it with APIKEY = \"your OpenAI API key\".")
    if "<your" in constants.APIKEY:
        sys.exit("Please put your own OpenAI API key in constants.py.")
    os.environ["OPENAI_API_KEY"] = constants.APIKEY


def load_documents(folder=DATA_FOLDER):
    """1. LOAD: one Document per PDF page, or per text/markdown file."""
    documents = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() == ".pdf":
            documents += PyPDFLoader(str(path)).load()
        elif path.suffix.lower() in (".txt", ".md"):
            documents += TextLoader(str(path), encoding="utf-8").load()
    if not documents:
        sys.exit("No documents found in the %s/ folder." % folder)
    return documents


def build_vectorstore(embeddings, persist=PERSIST):
    """2-4. SPLIT the documents, EMBED the chunks and STORE them in Chroma."""
    if persist and os.path.exists(PERSIST_FOLDER):
        print("Reusing index...\n")
        return Chroma(persist_directory=PERSIST_FOLDER, embedding_function=embeddings)

    documents = load_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)
    print("Loaded %d pages/files, split into %d chunks." % (len(documents), len(chunks)))
    return Chroma.from_documents(chunks, embeddings,
                                 persist_directory=PERSIST_FOLDER if persist else None)


def format_history(chat_history):
    return "\n".join("User: %s\nAssistant: %s" % (q, a) for q, a in chat_history[-5:])


def ask(question, chat_history, retriever, llm):
    """5-6. RETRIEVE the best chunks for the question and let ChatGPT ANSWER from them."""
    # A follow-up such as "and how does that relate to embeddings?" is first rewritten into a full question
    if chat_history:
        question = (CONDENSE_PROMPT | llm | StrOutputParser()).invoke(
            {"history": format_history(chat_history), "question": question})
    chunks = retriever.invoke(question)
    context = "\n\n".join(chunk.page_content for chunk in chunks)
    answer = (ANSWER_PROMPT | llm | StrOutputParser()).invoke(
        {"context": context, "question": question})
    return answer, chunks


def format_sources(chunks):
    sources = []
    for chunk in chunks:
        name = Path(chunk.metadata.get("source", "?")).name
        page = chunk.metadata.get("page")
        label = name if page is None else "%s p.%d" % (name, page + 1)
        if label not in sources:
            sources.append(label)
    return ", ".join(sources)


def main():
    load_api_key()
    model = "gpt-4o-mini"
    try:
        import constants
        model = getattr(constants, "MODEL", model)
    except ImportError:
        pass

    vectorstore = build_vectorstore(OpenAIEmbeddings())
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatOpenAI(model=model, temperature=0)

    query = None
    if len(sys.argv) > 1:
        query = sys.argv[1]

    chat_history = []
    while True:
        if not query:
            query = input("Prompt: ")
        if query in ['quit', 'q', 'exit']:
            sys.exit()
        answer, chunks = ask(query, chat_history, retriever, llm)
        print(answer)
        print("(sources: %s)\n" % format_sources(chunks))

        chat_history.append((query, answer))
        query = None


if __name__ == "__main__":
    main()