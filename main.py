from langgraph.graph import END, StateGraph, START
from nodes import retrieve, grade_documents, generate, transform_query, hallucination_grader, answer_grader
from state import GraphState

# --- CONDITIONAL EDGES ---

def decide_to_generate(state):
    """
    Determines whether to generate an answer, or re-generate a question.
    """
    filtered_documents = state["documents"]
    retry_count = state.get("retry_count", 0)

    if not filtered_documents:
        # All documents were irrelevant
        if retry_count > 3: 
             return "generate" # Just force an answer if we tried too many times
        print("---DECISION: ALL DOCUMENTS IRRELEVANT, TRANSFORM QUERY---")
        return "transform_query"
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return "generate"

def grade_generation_v_documents_and_question(state):
    """
    Determines whether the generation is grounded in the document and answers question.
    """
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]
    retry_count = state.get("retry_count", 0)
    
    if retry_count > 3:
        return "useful" # Safety valve to prevent infinite loops

    # 1. Check Hallucination
    score = hallucination_grader.invoke({"documents": documents, "generation": generation})
    grade = score.binary_score

    if grade == "yes":
        print("---DECISION: GENERATION IS GROUNDED---")
        
        # 2. Check Answer Relevance
        score = answer_grader.invoke({"question": question, "generation": generation})
        grade = score.binary_score
        
        if grade == "yes":
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        else:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return "not useful"
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED (HALLUCINATION)---")
        return "not supported"

# --- BUILD GRAPH ---
workflow = StateGraph(GraphState)

# Define Nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("transform_query", transform_query)

# Define Edges
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")

# Logic: Document Grading -> Generate OR Rewrite
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    },
)

# Logic: Generation Grading -> End OR Rewrite (if hallucinated/bad answer)
workflow.add_conditional_edges(
    "generate",
    grade_generation_v_documents_and_question,
    {
        "useful": END,               # Perfect answer
        "not useful": "transform_query", # Grounded but didn't answer question -> Search again
        "not supported": "transform_query", # Hallucinated -> Search again
    },
)

workflow.add_edge("transform_query", "retrieve")

# --- COMPILE & RUN ---
app = workflow.compile()

if __name__ == "__main__":
    # Test: A tricky question that requires specific knowledge from the blog
    inputs = {"question": "What are the components of a memory stream?", "retry_count": 0}
    
    print(f"--- Processing Question: {inputs['question']} ---")
    
    for output in app.stream(inputs):
        pass # The nodes will print their status
            
    print("\n---FINAL GENERATION---\n")
    # Access the final state from the stream
    print(output['generate']['generation'])