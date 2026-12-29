
from langchain_openrouter import ChatOpenRouter
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

llm = ChatOpenRouter(model="nvidia/nemotron-3.5-super-vl:free")
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),

    MessagesPlaceholder(variable_name="history"),

    ("human", "{question}")
])

parser = StrOutputParser()

chain = prompt | llm | parser

history = []

while True:

    question = input("You: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    x = ""

    for chunk in chain.stream(
        {
            "history":history,
            "question":question
        }
    ):
        print(chunk, end = "", flush=True)
        x+=chunk

    print("\n")
    print(x)
    print("\n")

    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=x))