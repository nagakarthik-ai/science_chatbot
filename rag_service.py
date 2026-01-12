#from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.memory import ConversationBufferMemory
from langchain_core.pydantic_v1 import root_validator
from langchain.chat_models import ChatOpenAI
from langchain.embeddings.openai import OpenAIEmbeddings
#from langchain.memory import ConversationBufferMemory
from langchain.memory.buffer import ConversationBufferMemory
from dotenv import load_dotenv
import pickle

load_dotenv()

# Load LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Load Vector DB
embeddings = OpenAIEmbeddings()
vector_db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# Load Knowledge Graph
with open("kg_graph.pkl", "rb") as f:
    graph = pickle.load(f)
print("kg loaded")

# Memory store per session
memory_store = {}

def get_memory(session_id: str):
    if session_id not in memory_store:
        memory_store[session_id] = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
    return memory_store[session_id]
print("Memory store per session is set")

#Retrive vector DB
def retrieve_from_vector_db(query, k=3):
    docs = vector_db.similarity_search(query, k=k)
    return "\n".join([d.page_content for d in docs])
print("Data retrived from vector DB")

#Retrive vector KG
def retrieve_from_kg(query):
    facts = []
    for u, v, data in graph.edges(data=True):
        if query.lower() in u.lower() or query.lower() in v.lower():
            facts.append(f"{u} {data['relation']} {v}")
    return "\n".join(facts[:5])
print("Data retrived from KG")


#core RAG service function
def chat(session_id: str, question: str) -> str:
    memory = get_memory(session_id)

    vector_context = retrieve_from_vector_db(question)
    kg_context = retrieve_from_kg(question)

    chat_history = memory.load_memory_variables({}).get("chat_history", [])

    prompt = f"""
    You are an AI assistant.
    Answer ONLY using the provided context.
    Use chat history to resolve follow-up questions.

    Chat History:
    {chat_history}

    Vector Context:
    {vector_context}

    Knowledge Graph Facts:
    {kg_context}

    Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    memory.save_context(
        {"input": question},
        {"output": response.content}
    )

    return response.content


#Quick Local Test
if __name__ == "__main__":
    print(chat("test_session", "What is Radioactivity?"))
    print(chat("test_session", "what are the units of Radioactivity?"))
