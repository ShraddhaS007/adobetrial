import streamlit as st, requests, os

API = os.environ.get("API_URL","http://localhost:8000")

st.set_page_config(page_title="Document Intelligence", layout="wide")

st.title("📄 Persona-Driven Document Intelligence")

# 1) Upload
up = st.file_uploader("Upload a PDF", type=["pdf"])
if up and st.button("Process"):
    files = {"file": (up.name, up.getvalue(), "application/pdf")}
    r = requests.post(f"{API}/upload", files=files)
    if r.ok:
        st.session_state["meta"] = r.json()
        st.success(f"Processed: {up.name}")
    else:
        st.error(r.text)

meta = st.session_state.get("meta")
if meta:
    left, right = st.columns([1,2])
    with left:
        st.subheader("Outline")
        for h in meta["outline"]:
            st.write(f"- **{h['level']}** · p{h['page_num']} — {h['text']}")
        st.caption(f"Sections extracted: {meta['sections_count']}")
    with right:
        st.subheader("Run Insights")
        persona = st.text_input("Persona", "Product Manager")
        task = st.text_area("Task", "Identify key findings and limitations.")
        if st.button("Generate Insights"):
            r = requests.post(f"{API}/analyze", json={
                "filename": meta["filename"], "persona": persona, "task": task
            })
            if r.ok:
                res = r.json()
                st.markdown("### 🔎 Top relevant sections")
                for row in res["top_sections"]:
                    st.write(f"**#{row['rank']}** p{row['page']}: {row['section_title']}  · score {row['score']}")
                st.markdown("### ✨ Refined excerpts")
                for item in res["refined"]:
                    st.write(f"**p{item['page']} — {item['section_title']}**")
                    st.write(item["refined_text"])
            else:
                st.error(r.text)
