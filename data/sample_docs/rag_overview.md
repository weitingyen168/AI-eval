# Retrieval-Augmented Generation (RAG)

Retrieval-augmented generation (RAG) is an architecture that combines a
retrieval step with a generative language model. Instead of relying only on the
knowledge stored in the model's weights, RAG first retrieves relevant documents
from an external knowledge base and then generates an answer grounded in those
retrieved documents. This reduces hallucination and lets the system answer
questions about private or up-to-date data without retraining the model.

## Chunking

Documents are usually too large to embed as a single unit, so they are split
into smaller passages called chunks. Chunking matters because it lets retrieval
return focused, relevant context that fits within the model's context window.
Chunks that are too large dilute relevance; chunks that are too small lose
context. Overlap between chunks helps preserve meaning across boundaries.

## Embeddings and the Vector Database

Each chunk is converted into an embedding, a numeric vector that captures its
semantic meaning. These embeddings are stored in a vector database along with
metadata such as the source file. At query time, the user's question is also
embedded, and the vector database performs a similarity search to find the
chunks whose embeddings are closest to the question.

## Generation

The retrieved chunks are inserted into the prompt as context, and the language
model generates an answer using only that context. A good RAG system cites its
sources and declines to answer when the context does not contain the answer.

## Evaluation

RAG systems are evaluated on dimensions such as faithfulness (is the answer
supported by the retrieved context?), answer relevance (does the answer address
the question?), and context relevance (were the retrieved chunks relevant?).
Measuring these helps catch hallucination and retrieval failures before they
reach users.
