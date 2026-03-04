from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser  #(not support in this version )
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")

# Define Schema
class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age: int = Field(gt=18, description="Age of the Person")
    city: str = Field(description="name of the city person belongs to")

# Create Parser
parser = PydanticOutputParser(pydantic_object=Person)

# Prompt Template
template = PromptTemplate(
    template="Generate the name, age and city of a fictional {place} person \n {format_instructions}",
    input_variables=["place"],
    partial_variables={"format_instructions":parser.get_format_instructions()}
    )

#prompt =template.invoke({"place":"indian"})
#result = model.invoke(prompt)
#final_result = parser.parse(result.content)

#Chain method
chain = template | model | parser
final_result = chain.invoke({'place':'indian'})

print(final_result)


#Modern Langchain Method 
#structured_model = model.with_structured_output(Person)
#result = structured_model.invoke("generate a fictional Indian Person")
