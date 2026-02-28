import pandas as pd
import gradio as gr
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

# Aviation skills
skills_list = [
    "avionics", "radar", "navigation", "aircraft",
    "boeing", "airbus", "maintenance", "corrosion",
    "painting", "pilot", "flight hours", "aog",
    "logistics", "faa"
]

def extract_skills(text):
    text = text.lower()
    return [skill for skill in skills_list if skill in text]

def generate_explanation(candidate_skills, job_skills, score):
    matched = list(set(candidate_skills) & set(job_skills))
    
    if score > 0.60:
        level = "Good match"
    elif score > 0.40:
        level = "Moderate match"
    else:
        level = "Low match"
    
    return f"{level}. Matches skills: {', '.join(matched)}"

def screen_resumes(files, job_description):
    resumes = {}
    
    for file in files:
        reader = PdfReader(file.name)
        text = ""
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()
        resumes[file.name] = text
    
    job_skills = extract_skills(job_description)
    job_embedding = model.encode(job_description, convert_to_tensor=True)
    
    results = []
    
    for filename, text in resumes.items():
        resume_embedding = model.encode(text, convert_to_tensor=True)
        score = util.cos_sim(job_embedding, resume_embedding).item()
        
        candidate_skills = extract_skills(text)
        explanation = generate_explanation(candidate_skills, job_skills, score)
        
        results.append({
            "Candidate": filename,
            "Score": round(score, 3),
            "Skills": ", ".join(candidate_skills),
            "Explanation": explanation
        })
    
    df = pd.DataFrame(results)
    df = df.sort_values(by="Score", ascending=False)
    return df

interface = gr.Interface(
    fn=screen_resumes,
    inputs=[
        gr.File(file_count="multiple", label="Upload Resume PDFs"),
        gr.Textbox(lines=6, label="Job Description")
    ],
    outputs=gr.Dataframe(label="Candidate Ranking"),
    title="Aviation Resume Screening AI",
    description="Upload aviation resumes and rank candidates based on job requirements."
)

if __name__ == "__main__":
    interface.launch()