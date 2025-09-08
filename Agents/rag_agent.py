from dotenv import load_dotenv
import os
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage
from operator import add as add_messages
from langchain_openai import AzureChatOpenAI
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool

load_dotenv()

llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    temperature = 0
    )
embeddings = AzureOpenAIEmbeddings(
    model="text-embedding-ada-002"
)
pdf_path = "Agents/Stock_Market_Performance_2024.pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(F"PDF file not found: {pdf_path}")

pdf_loader = PyPDFLoader(pdf_path)

# check if the pdf is there

try:
    pages = pdf_loader.load()
    print(f"Pdf loaded successfully with: {len(pages)} pages")
except Exception as e:
    print(f"Error loading pdf {str(e)}")
    raise

# chunking process
text_splitter =RecursiveCharacterTextSplitter(
    chunk_size =1000,
    chunk_overlap = 200
)
pages_split = text_splitter.split_documents(pages)

persist_directory = r"/home/festus/langgraph-tutorial/Agents"
collection_name = "stock_markets"

# if collection doe snot exist we create it using the os module

if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)
    
try:
    vectorstore = Chroma.from_documents(
        documents = pages_split,
        embedding = embeddings,
        persist_directory = persist_directory,
        collection_name = collection_name
    )
    print("Created ChromaDB vector store!")
except Exception as e:
    print(f"Error Setting up chroma db {str(e)}")
    raise
# create retriever
retriever = vectorstore.as_retriever(
    search_type  = "similarity",
    search_kwargs = {"k": 5} #amount of chunks to return
)
@tool
def retriever_tool(query: str) -> str:
    """
    This tool searches and returns the information from the Stock Market Performance 2024 document.
    """
    docs = retriever.invoke(query)
    
    if not docs:
        return "I found no relevant information in the Stock Market Performance 2024 document."
    
    results = []
    for i, doc in enumerate(docs):
        results.append(f"Document {i+1}:\n{doc.page_content}")
        
    return "\n\n".join(results)

tools = [retriever_tool]

llm = llm.bind_tools(tools)

class AgentState(TypedDict):
    # Check if the last message contains tool calls
    messages: Annotated[Sequence[BaseMessage], add_messages]
    
def should_continue(state: AgentState):
    #check if the last message contains tool calls
    result = state['messages'][-1]
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0

system_prompt = """
You are an intelligent AI assistant who answers questions about Stock Market Performance in 2024 based on the PDF document loaded into your knowledge base.
Use the retriever tool available to answer questions about the stock market performance data. You can make multiple calls if needed.
If you need to look up some information before asking a follow up question, you are allowed to do that!
Please always cite the specific parts of the documents you use in your answers.
"""

tools_dict = {our_tool.name: our_tool for our_tool in tools}

# LLM Agent
def call_llm(state: AgentState) -> AgentState:
    messages = list(state['messages'])
    messages = [SystemMessage(content = system_prompt)] + messages
    message = llm.invoke(messages)
    return {"messages": [message]}

# retriever agent
def take_action(state: AgentState) -> AgentState:
    """Execute tool calls from the LLM's response."""
    tool_calls = state['messages'][-1].tool_calls
    results=[]
    for t in tool_calls:
        print(f"Calling tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")
        
        if not t['name'] in tools_dict: #check if a valid tool is present
            print(f"\nTool: {t['name']} does not exists")
            result = "Incorrect tool name, Please retry and make sure to choose tools from the existing list"
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")
            
        # appends tool message
        results.append(ToolMessage(tool_call_id=t['id'], name =t['name'], content=str(result)))
        
    print("Tools execution complete. Back to the model")
    return {"messages": results}

graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)

graph.add_conditional_edges(
    "llm",
    should_continue,
    {True: "retriever_agent", False: END}
)
graph.add_edge("retriever_agent", "llm")
graph.set_entry_point("llm")

rag_agent = graph.compile()

def running_agent():
    print("\n=== RAG AGENT===")
    
    while True:
        user_input = input("\nWhat is your question: ")
        if user_input.lower() in ['exit', 'quit']:
            break
        messages = [HumanMessage(content=user_input)]
        
        result = rag_agent.invoke({"messages": messages})
        print("\n=== ANSWER ===")
        print(result['messages'][-1].content)
running_agent()