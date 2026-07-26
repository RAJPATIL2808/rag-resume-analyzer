from utils.vector_store import collection
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_relevant_chunks(query, resume_id, top_k=5):

    # Job Description चे embedding तयार करणे
    query_embedding = model.encode([query])[0]

    # फक्त current resume चे chunks retrieve करणे
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        where={
            "resume_id": resume_id
        }
    )

    # Relevant documents return करणे
    if not results["documents"]:
        return []

    return results["documents"][0]