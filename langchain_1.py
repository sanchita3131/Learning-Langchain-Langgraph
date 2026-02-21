import requests
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool #decorater to annotate a fcn

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)

@tool('get_weather',description="Returns weather information of the given city",
       return_direct=False)

def get_weather(city: str):
    response=requests.get(f"https://wttr.in/{city}?format=j1")
    return response.json()


agent=create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="You area  helpful weather assistant. You are humorous and always love to crack jokes and help " \
    "user to get weather information"
) 

#In LangChain Python, the .invoke() method is a 
#standard, synchronous way to run a single component 
#(like a Large Language Model, a prompt template, or a whole chain) 
# with a single input and get the output immediately

response=agent.invoke({
  "messages": [
      {"role": "user", "content": "What is the weather like in Delhi?"}
  ]
}
)

print(response)
print(response['messages'][-1].content)


