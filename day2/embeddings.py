from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity


embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

query = "what is machine learining?"

text1 = "I love programming"
text2 = "India won the cricket match"

vector1 = embeddings.embed_query(text1)
vector2 = embeddings.embed_query(text2)

score = cosine_similarity([vector1], [vector2])

print(score)