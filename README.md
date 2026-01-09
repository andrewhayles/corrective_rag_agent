# Corrective RAG Agent

A self-correcting retrieval-augmented generation (RAG) agent built with **LangGraph** and **Google Gemini**.

## Key Features
* **Graph Architecture:** Uses LangGraph to manage state and cyclic workflows.
* **Self-Correction:** Automatically rewrites search queries if retrieval quality is low.
* **Hallucination Grading:** Verifies that answers are grounded in retrieved documents before showing them to the user.
* **Tech Stack:** Python, LangGraph, LangChain, ChromaDB, Google Gemini 2.0 Flash.