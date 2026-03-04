from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StructuredOuputParser, ResponseSchema

load_dotenv()

model = ChatGroq(model="llama-3.1-8b-instant")

schema = [
    ResponseSchema(name="fact_1", description="fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="fact 3 about the topic"),
]

parser = StructuredOuputParser.from_Response_schema(schema)

template = PromptTemplate(
    template="Give 3 fact about {topic} \n {format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction":parser.get_format_instructions()}
)

prompt = template.invoke({"topic":'black hole'})
result = model.invoke(prompt)

final_result = parser.parse(result.content)

print(final_result)