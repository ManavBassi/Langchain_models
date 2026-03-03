from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()   

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens=100,
    temperature=0.7)


llm = ChatHuggingFace(llm=llm)

response = llm.invoke("which is favourite food of  india?")
print(response.content)