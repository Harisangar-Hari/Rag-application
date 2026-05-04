
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from llm import get_llm
from embedder import load_embeddings
from langchain_classic.chains.question_answering import load_qa_chain  # new import

# Load embeddings once
db = load_embeddings()
retriever = db.as_retriever(search_kwargs={"k": 3})

# Define prompt once
PROMPT_TEMPLATE = """
You are an HR policy assistant.

If not found, say: "I could not find this in the HR policy."

Context:
{context}

Question:
{question}

Answer clearly.
"""

prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

# Get LLM once
llm = get_llm()

# Build combine_documents_chain explicitly
combine_docs_chain = load_qa_chain(
    llm=llm,
    chain_type="stuff",  # or "map_reduce", "refine"
    prompt=prompt
)

# Build the QA chain correctly
qa_chain = RetrievalQA(
    retriever=retriever,
    combine_documents_chain=combine_docs_chain,
    return_source_documents=False  # optional
)

def get_rag_chain(): 
    # simply return the prebuilt chain
    return qa_chain
