#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install langgraph langsmith langchain langchain_groq langchain_community')


# In[2]:


from typing import Annotated
from typing_extensions import TypedDict


# In[4]:


get_ipython().system('pip install arxiv wikipedia')


# In[6]:


## Working With Tools

from langchain_community.utilities import ArxivAPIWrapper,WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun

## Arxiv And Wikipedia tools
arxiv_wrapper=ArxivAPIWrapper(top_k_results=1,doc_content_chars_max=300)
arxiv_tool=ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper=WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=300)
wiki_tool=WikipediaQueryRun(api_wrapper=api_wrapper)


# In[7]:


wiki_tool.invoke("who is Sharukh Khan")


# In[8]:


arxiv_tool.invoke("Attention is all you need")


# In[10]:


tools=[wiki_tool]


# In[11]:


## Langgraph Application
from langgraph.graph.message import add_messages
class State(TypedDict):
  messages:Annotated[list,add_messages]


# In[12]:


from langgraph.graph import StateGraph,START,END


# In[45]:


graph_builder= StateGraph(State)


# In[14]:


from langchain_groq import ChatGroq


# In[15]:


from google.colab import userdata
groq_api_key=userdata.get("groq_api_key")


# In[17]:


llm=ChatGroq(groq_api_key=groq_api_key,model_name="Gemma2-9b-It")
llm


# In[39]:


llm_with_tools=llm.bind_tools(tools=tools)


# In[40]:


def chatbot(state:State):
  return {"messages":[llm_with_tools.invoke(state["messages"])]}


# In[41]:


from langgraph.prebuilt import ToolNode,tools_condition


# In[46]:


graph_builder.add_node("chatbot",chatbot)
tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)

graph_builder.add_conditional_edges(
    "chatbot",
    tools_condition,
)
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge(START,"chatbot")


# In[47]:


graph=graph_builder.compile()


# In[48]:


from IPython.display import Image, display

try:
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception:
    # This requires some extra dependencies and is optional
    pass


# In[36]:


user_input="Hi there!, My name is John"

events=graph.stream(
     {"messages": [("user", user_input)]},stream_mode="values"
)

for event in events:
  event["messages"][-1].pretty_print()


# In[37]:


user_input = "what is RLHF."

# The config is the **second positional argument** to stream() or invoke()!
events = graph.stream(
    {"messages": [("user", user_input)]},stream_mode="values"
)
for event in events:
    event["messages"][-1].pretty_print()

