from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(max_new_tokens=100,
    temperature=0.4)
    )

llm = ChatHuggingFace(llm=llm)

response = llm.invoke("which is favourite food of  india?")
print(response.content)