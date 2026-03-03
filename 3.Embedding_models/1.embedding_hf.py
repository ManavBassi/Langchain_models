from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np



embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
document = [
    "which is favourite food of  india?",
    "which is favourite food of  pakistan?",
    "which is favourite food of  china?",
]
response = embeddings.embed_query("which is favourite food of  country?")

result = embeddings.embed_documents(document)

score = cosine_similarity([response],result)[0]
print(score)



