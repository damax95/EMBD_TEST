import ollama
from sklearn.metrics.pairwise import cosine_similarity

def get_embedding(text, text_type="document"):
    prefix = "search_document: " if text_type == "document" else "search_query: "
    response = ollama.embeddings(
        model="nomic-embed-text:v1.5",
        prompt=f"{prefix}{text}"
    )
    return response["embedding"]

def similarity_score(text1, text2):
    emb1 = get_embedding(text1, "document")
    emb2 = get_embedding(text2, "document")
    
    similarity = cosine_similarity([emb1], [emb2])[0][0]
    return similarity

x = "Hi my name is Mohammed"
y = "How are you doing?"

print(f"Similarity X vs Y: {similarity_score(x, y):.3f}")
