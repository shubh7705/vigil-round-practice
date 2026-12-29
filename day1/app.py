from typing import Literal
from pydantic import BaseModel, Field
from langchain_openrouter import ChatOpenRouter
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

class customer(BaseModel):
    customer_name : str = Field(description= "Name of customer") 
    email : str = Field(description="Email")
    category : Literal["Technical", "Billing", "Account", "Other"]
    priority : Literal[	"Low", "Medium", "High", "Critical"]
    sentiment : Literal["Positive", "Negative", "Neutral"]
    summary : str = Field(max_length=200,description="Summary of the complaint")
    require_human : bool = Field(description="Weather human required or not")
    suggested_actions: list[str]

llm = ChatOpenRouter(model = "nvidia/nemotron-3.5-super-vl:free")

llm_with_strcture = llm.with_structured_output(customer,method="json_schema")

prompt = ChatPromptTemplate.from_messages([("system" , "You are a helpful assistant. Converts the given query into structured format"),
("human","{query}")])


chain = prompt | llm_with_strcture

response = chain.invoke({"query" : "Hi, my name is Rahul Patil. My email is rahul@example.com.I have been charged twice for my monthly subscription.I contacted support three times but nobody responded.I am extremely frustrated and want my money back immediately."})

print(response.model_dump_json(indent=4))


