from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate   # it can run but there is a issue so you can use openai is the better

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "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",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# 1st prompt-detailed report

template1 = PromptTemplate(
    template = 'write a detailed report about {topic}',
    input_variables = ['topic']
)

# 2nd prompt-summary

template2 = PromptTemplate(
    template = 'write a 5 lines on the following text./n  {text}',
    input_variables = ['text']
)

prompt1 = template1.invoke({'topic': 'Artificial Intelligence'})
result = model.invoke(prompt1)

prompt2 = template2.invoke({'text': result.content})

result1 = model.invoke(prompt2)

print(result1.content)

