from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")

parser = JsonOutputParser()

template = PromptTemplate(
    template="give me the name, age and city of a fictional person \n {format_instruction}",
    input_variables=[],
    partial_variables={"format_instruction":parser.get_format_instructions()}
)

#prompt = template.format()

#result = model = model.invoke(prompt)

#final_result = parser.parse(result.content)

chain = template | model | parser # this is a chain method
result = chain.invoke({})


print(result)
print(result['name'])
print(type(result))