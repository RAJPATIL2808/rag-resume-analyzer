from flask import Flask, render_template, request
from utils.text_splitter import split_text
from utils.embeddings import create_embeddings
from utils.vector_store import store_embeddings
from utils.retriever import retrieve_relevant_chunks
from utils.llm import generate_analysis
from utils.pdf_loader import extract_text

import os
import uuid


app = Flask(__name__)


# Resume upload folder
UPLOAD_FOLDER = "data/resumes"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# Home Page
@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# Resume Upload + Analysis
@app.route("/upload", methods=["POST"])
def upload():

    # 1. Resume receive करणे
    resume = request.files["resume"]


    # 2. Job Description receive करणे
    job_description = request.form["job_description"]


    # 3. प्रत्येक resume ला unique ID देणे
    resume_id = str(
        uuid.uuid4()
    )


    # 4. Resume save करण्यासाठी path
    pdf_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        resume.filename
    )


    # 5. PDF save करणे
    resume.save(
        pdf_path
    )


    # 6. PDF मधून text extract करणे
    text = extract_text(
        pdf_path
    )


    # 7. Text चे छोटे chunks बनवणे
    chunks = split_text(
        text
    )


    # 8. प्रत्येक chunk चे embeddings तयार करणे
    embeddings = create_embeddings(
        chunks
    )


    # 9. Chunks + embeddings + resume_id
    #    ChromaDB मध्ये store करणे
    store_embeddings(
        chunks,
        embeddings,
        resume_id
    )


    # 10. फक्त CURRENT resume मधून
    #     relevant chunks शोधणे
    relevant_chunks = retrieve_relevant_chunks(
        job_description,
        resume_id,
        top_k=5
    )


    # 11. Relevant resume chunks +
    #     Job Description Gemini ला देणे
    analysis = generate_analysis(
        job_description,
        relevant_chunks
    )


    # 12. Result page दाखवणे
    return render_template(
        "result.html",
        analysis=analysis
    )


# Run Flask
if __name__ == "__main__":

    app.run(
        debug=True
    )