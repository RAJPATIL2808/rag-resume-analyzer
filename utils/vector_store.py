import chromadb

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_or_create_collection(
    name="resume_collection"
)


def store_embeddings(chunks, embeddings, resume_id):

    # प्रत्येक chunk साठी unique ID
    ids = [
        f"{resume_id}_chunk_{i}"
        for i in range(len(chunks))
    ]

    # प्रत्येक chunk सोबत resume_id metadata म्हणून store करणे
    metadatas = [
        {"resume_id": resume_id}
        for _ in chunks
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return len(chunks)