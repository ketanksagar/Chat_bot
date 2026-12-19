# Week 6 - ChatGPT on my own documents

## What I did
I used the `chatgpt-retrieval` code from the course video to build a chatbot that answers
questions from my own documents. My documents are 7 Wikipedia articles on how modern AI works,
downloaded with `fetch_docs.py` and saved as text files in the `data/` folder:

| File | Article |
|---|---|
| `Artificial_intelligence.txt` | [Artificial intelligence](https://en.wikipedia.org/wiki/Artificial_intelligence) |
| `Machine_learning.txt` | [Machine learning](https://en.wikipedia.org/wiki/Machine_learning) |
| `Neural_network.txt` | [Neural network (machine learning)](https://en.wikipedia.org/wiki/Neural_network_(machine_learning)) |
| `Transformer.txt` | [Transformer (deep learning)](https://en.wikipedia.org/wiki/Transformer_(deep_learning)) |
| `Large_language_model.txt` | [Large language model](https://en.wikipedia.org/wiki/Large_language_model) |
| `Retrieval_augmented_generation.txt` | [Retrieval-augmented generation](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) |
| `Word_embedding.txt` | [Word embedding](https://en.wikipedia.org/wiki/Word_embedding) |

## How it works (`chatgpt.py`)
1. **Load** every document in `data/`.
2. **Split** the text into chunks of about 1000 characters (150 overlap).
3. **Embed** each chunk into a vector with OpenAI embeddings.
4. **Store** the vectors in a Chroma vector database (kept in memory, rebuilt each run).
5. **Retrieve** the 4 chunks closest to the question.
6. **Answer**: ChatGPT gets only those chunks plus the question and answers from them. If the
   answer is not in the documents, it says so. The source files are printed under the answer.
   A follow-up question is first rewritten into a standalone question using the last 5 exchanges.

## Run it
```
pip install -r requirements.txt
python chatgpt.py
```
The 7 text files are already in `data/`. (`python fetch_docs.py` downloads them again from Wikipedia.)

## Note 
The OpenAI API key is read from `constants.py`. I removed my own key
from it before submitting, so please open `constants.py` and replace `<your OpenAI API key>` with
your own OpenAI API key before running the code.

## Example questions
- What is retrieval-augmented generation and why is it used?
- How does a transformer differ from earlier recurrent neural networks?
- What is a word embedding?
- How are large language models trained?
- How is machine learning different from artificial intelligence in general?
- What is the attention mechanism?
- What are the main types of machine learning?

A follow-up such as "And how does that relate to embeddings?" shows the conversation memory.
A question the documents cannot answer (for example "Who won the 2018 World Cup?") gets an
answer saying the information is not in the documents.