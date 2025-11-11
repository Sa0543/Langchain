from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = ["Virat Kohli : The run machine known for his passion, consistency, and match-winning chases",
"M. S. Dhoni : The calm finisher and legendary captain who redefined leadership under pressure",
"Sachin Tendulkar : The Master Blaster whose bat inspired a generation of cricketers",
"Rohit Sharma : The Hitman famed for his effortless timing and record-breaking double hundreds",
"Jasprit Bumrah : The yorker king with unorthodox action and world-class precision in any format"]

query = "Who is the run machine?"

doc_embedding = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)

similarity_scores = cosine_similarity([query_embedding], doc_embedding)

index,score = sorted(list(enumerate(similarity_scores[0])),key = lambda x:x[1])[-1]

print(query)
print(documents[index])
print(f"Similarity Score: {score}")