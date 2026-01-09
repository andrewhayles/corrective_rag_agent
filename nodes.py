import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
from state import GraphState

# --- 1. SETUP VECTOR STORE ---
# (Same setup as before - loading the Lilian Weng blog post)
urls = ["https://lilianweng.github.io/posts/2023-06-23-agent/"]
docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)
doc_splits = text_splitter.split_documents(docs_list)

# The embeddings will automatically use your GOOGLE_API_KEY environment variable
vectorstore = Chroma.from_documents(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding=GoogleGenerativeAIEmbeddings(model="models/text-embedding-004"),
)
retriever = vectorstore.as_retriever()

# --- 2. SETUP LLM & GRADERS ---
# The Chat model will automatically use your GOOGLE_API_KEY environment variable
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

# --- Grader 1: Document Relevance ---
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

structured_llm_grader = llm.with_structured_output(GradeDocuments)
system_prompt_grader = """You are a grader assessing relevance of a retrieved document to a user question. \n
    If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grade_prompt = ChatPromptTemplate.from_messages(
    [("system", system_prompt_grader), ("human", "Retrieved document: \n\n {document} \n\n User question: {question}")]
)
retrieval_grader = grade_prompt | structured_llm_grader

# --- Grader 2: Hallucinations (Groundedness) ---
class GradeHallucinations(BaseModel):
    """Binary score for hallucination check in generation."""
    binary_score: str = Field(description="Answer is grounded in the facts, 'yes' or 'no'")

structured_llm_hallucination = llm.with_structured_output(GradeHallucinations)
system_prompt_hallucination = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n
     Give a binary score 'yes' or 'no'. 'yes' means that the answer is fully supported by the facts."""
hallucination_prompt = ChatPromptTemplate.from_messages(
    [("system", system_prompt_hallucination), ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}")]
)
hallucination_grader = hallucination_prompt | structured_llm_hallucination

# --- Grader 3: Answer Relevance ---
class GradeAnswer(BaseModel):
    """Binary score to check if the answer addresses the question."""
    binary_score: str = Field(description="Answer addresses the question, 'yes' or 'no'")

structured_llm_answer = llm.with_structured_output(GradeAnswer)
system_prompt_answer = """You are a grader assessing whether an answer addresses / resolves a question. \n
     Give a binary score 'yes' or 'no'. 'yes' means that the answer resolves the question."""
answer_prompt = ChatPromptTemplate.from_messages(
    [("system", system_prompt_answer), ("human", "User question: \n\n {question} \n\n LLM generation: {generation}")]
)
answer_grader = answer_prompt | structured_llm_answer

# --- 3. DEFINE NODES ---

def retrieve(state: GraphState):
    print("---RETRIEVE---")
    question = state["question"]
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}

def generate(state: GraphState):
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    
    # Standard generation
    msg = f"You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. \n\n Context: {documents} \n\n Question: {question}"
    response = llm.invoke(msg)
    return {"generation": response.content}

def grade_documents(state: GraphState):
    print("---CHECK DOCUMENT RELEVANCE---")
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    for d in documents:
        score = retrieval_grader.invoke({"question": question, "document": d.page_content})
        grade = score.binary_score
        if grade == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            continue
            
    return {"documents": filtered_docs, "question": question}

def transform_query(state: GraphState):
    print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]
    
    # Re-write question
    msg = f"""Look at the input and try to reason about the underlying semantic intent / meaning. 
    Here is the initial question: {question} 
    Formulate an improved question."""
    response = llm.invoke(msg)
    
    return {"question": response.content, "retry_count": state.get("retry_count", 0) + 1}