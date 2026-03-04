from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")

#1st prompt -> detailed report
template1 = PromptTemplate(
    template="write a detailed report on {topic}",
    input_variables={"topic"}
)

#2nd prompt -> summary
template2 = PromptTemplate(
    template="write a 5 line summary on the following text. /n {text}",
    input_variables={"text"}
)

parser = StrOutputParser() # this's the easier code using help parser

chain = template1 | model | parser | template2 | model | parser  # this's the pipeline flow in chain

result = chain.invoke({"topic":"black hole"})

print(result)