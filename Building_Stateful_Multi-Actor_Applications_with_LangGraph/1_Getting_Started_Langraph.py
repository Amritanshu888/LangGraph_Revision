#!/usr/bin/env python
# coding: utf-8

# ## Chatbots With Langgraph

# In[ ]:


get_ipython().system('pip install langgraph langsmith')


# In[ ]:


get_ipython().system('pip install langchain langchain_groq langchain_community')


# In[ ]:


from google.colab import userdata
groq_api_key=userdata.get('groq_api_key')
langsmith=userdata.get('LANGSMITH_API_KEY')
print(langsmith)


# In[ ]:


import os
os.environ["LANGCHAIN_API_KEY"] = langsmith
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="CourseLanggraph"


# In[ ]:


from langchain_groq import ChatGroq


# In[ ]:


llm=ChatGroq(groq_api_key=groq_api_key,model_name="Gemma2-9b-It")
llm


# ## Start Building Chatbot Using Langgraph

# In[ ]:


from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages


# In[ ]:


class State(TypedDict):
  # Messages have the type "list". The `add_messages` function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
  messages:Annotated[list,add_messages]

graph_builder=StateGraph(State)


# In[ ]:


graph_builder


# In[ ]:


def chatbot(state:State):
  return {"messages":llm.invoke(state['messages'])}


# In[ ]:


graph_builder.add_node("chatbot",chatbot)


# In[ ]:


graph_builder


# In[ ]:


graph_builder.add_edge(START,"chatbot")
graph_builder.add_edge("chatbot",END)


# In[ ]:


graph=graph_builder.compile()


# In[ ]:


from IPython.display import Image, display
try:
  display(Image(graph.get_graph().draw_mermaid_png()))
except Exception:
  pass


# In[ ]:


while True:
  user_input=input("User: ")
  if user_input.lower() in ["quit","q"]:
    print("Good Bye")
    break
  for event in graph.stream({'messages':("user",user_input)}):
    print(event.values())
    for value in event.values():
      print(value['messages'])
      print("Assistant:",value["messages"].content)

