from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os, json

from extractor import PDFOutlineExtractor
from sectionizer import DocumentSectionizer
from ranking import QueryProcessor, HybridRanker, SubSectionAnalyzer

app = Flask(__name__)
UPLOADS = "uploads"; os.makedirs(UPLOADS, exist_ok=True)

# Load models once
MODEL_PATH = os.environ.get("MODEL_PATH", "all-MiniLM-L6-v2")
ranker = HybridRanker(model_path=MODEL_PATH, alpha=0.7)
sub_analyzer = SubSectionAnalyzer(model=ranker.model)
qproc = QueryProcessor()

# In-memory cache for demo
DOC_SECTIONS = {}   # {filename: [sections]}

@app.get("/health")
def health(): return {"ok": True}

@app.post("/upload")
def upload():
    if "file" not in request.files: return {"error":"no file"}, 400
    f = request.files["file"]
    name = secure_filename(f.filename); path = os.path.join(UPLOADS, name); f.save(path)

    # Outline
    outline = PDFOutlineExtractor(path).get_outline()

    # Sections
    sections = DocumentSectionizer(path).get_sections()
    DOC_SECTIONS[name] = sections

    return jsonify({"filename": name, "title": outline.get("title",""),
                    "outline": outline.get("outline", []), "sections_count": len(sections)})

@app.post("/analyze")
def analyze():
    data = request.json or {}
    persona = data.get("persona",""); task = data.get("task",""); filename = data.get("filename")
    if not filename or filename not in DOC_SECTIONS: return {"error":"unknown filename"}, 400

    query = f"User Persona: {persona}. Task: {task}"
    keywords = qproc.get_keywords(query)
    ranked, q_emb = ranker.rank_sections(query, keywords, DOC_SECTIONS[filename].copy())

    top = []
    for i, sec in enumerate(ranked[:10]):
        top.append({"rank": i+1, "section_title": sec["section_title"],
                    "page": sec["page_number"], "score": round(sec["relevance_score"],4)})

    refined = []
    for sec in ranked[:5]:
        refined.append({"section_title": sec["section_title"],
                        "page": sec["page_number"],
                        "refined_text": sub_analyzer.get_refined_text(sec["content"], q_emb)})

    return jsonify({"query": query, "top_sections": top, "refined": refined})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
