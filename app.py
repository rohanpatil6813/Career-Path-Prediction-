import streamlit as st
import pandas as pd
import joblib
import os
import io
import time
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import LabelEncoder
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet

import google.generativeai as genai

# ==========================
# STREAMLIT CONFIG
# ==========================
st.set_page_config(
    page_title="Career Path Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Career Path Prediction + AI Assistant")

# ==========================
# GEMINI SETUP
# ==========================
if "GEMINI_API_KEY" not in st.secrets:
    st.error("⚠ Please add GEMINI_API_KEY in .streamlit/secrets.toml")
    st.stop()

genai.configure(api_key=st.secrets["GEMINI_API_KEY"])

# ✅ CONFIRMED WORKING MODEL
model_gemini = genai.GenerativeModel("models/gemini-2.5-flash")

# ==========================
# SAFE GEMINI CALL
# ==========================
def ask_ai(prompt: str) -> str:
    time.sleep(2)  # prevent burst requests
    response = model_gemini.generate_content(prompt)
    return response.text

# ==========================
# LOAD ML MODEL
# ==========================
@st.cache_resource
def load_model():
    if os.path.exists("student_model.pkl"):
        return joblib.load("student_model.pkl")
    return None

# ==========================
# PDF GENERATION
# ==========================
def create_pdf(student_data, ai_text, student_img=None):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("🎓 Career Path Report", styles["Title"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Student Information</b>", styles["Heading2"]))
    for k, v in student_data.items():
        story.append(Paragraph(f"<b>{k}:</b> {v}", styles["Normal"]))

    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>AI Career Guidance</b>", styles["Heading2"]))
    story.append(Paragraph(ai_text.replace("\n", "<br/>"), styles["Normal"]))

    if student_img:
        try:
            img_path = "temp_img.png"
            Image.open(student_img).save(img_path)
            story.append(Spacer(1, 12))
            story.append(RLImage(img_path, width=150, height=150))
        except:
            pass

    doc.build(story)
    buffer.seek(0)
    return buffer

# ==========================
# RADAR CHART
# ==========================
def plot_radar(name, marks, hobby_count, cert_count):
    labels = ["Marks", "Hobbies", "Certificates"]
    values = [marks, hobby_count, cert_count]

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(subplot_kw=dict(polar=True))
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.3)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.set_title(f"{name}'s Profile Overview")

    st.pyplot(fig)

# ==========================
# INPUT SECTION
# ==========================
uploaded_img = st.file_uploader(
    "🖼 Upload Student Image (optional)",
    type=["jpg", "jpeg", "png"]
)

mode = st.radio("Choose input method:", ["✍️ Manual Entry", "📂 Upload CSV"])

df = None
required_cols = ["Name", "Marks", "Hobby", "Certificates", "Skills"]

if mode == "✍️ Manual Entry":
    name = st.text_input("Full Name", "Student Name")
    marks = st.number_input("Marks (%)", 0, 100, 75)
    hobby = st.text_input("Hobbies", "Coding, Reading")
    certificates = st.text_input("Certificates", "Python")
    skills = st.text_area("Skills", "Problem Solving, Creativity")

    df = pd.DataFrame([{
        "Name": name,
        "Marks": marks,
        "Hobby": hobby,
        "Certificates": certificates,
        "Skills": skills
    }])
else:
    file = st.file_uploader("Upload CSV", type=["csv"])
    if file:
        df = pd.read_csv(file)
        for c in required_cols:
            if c not in df.columns:
                df[c] = "N/A"
        st.success("CSV Loaded Successfully")
        st.write(df)

# ==========================
# USER PROMPT
# ==========================
user_prompt = st.text_area(
    "💬 Ask AI (career analysis, roadmap, motivation, etc.)",
    height=160
)

# ==========================
# PREDICT BUTTON
# ==========================
if df is not None and st.button("🔍 Predict Career Path & Analyze"):

    if "ai_done" not in st.session_state:
        model = load_model()
        if model:
            df_proc = df.copy()
            le = LabelEncoder()
            df_proc["Hobby"] = le.fit_transform(df_proc["Hobby"].astype(str))
            df_proc["Certificates"] = le.fit_transform(df_proc["Certificates"].astype(str))
            df["Career Prediction"] = model.predict(df_proc)
        else:
            df["Career Prediction"] = "Model not found"

        if user_prompt:
            final_prompt = f"""
Student Profile:
{df.iloc[0].to_dict()}

User Request:
{user_prompt}

Provide:
1. Career suitability explanation
2. Skill gap analysis
3. 3-year career roadmap
4. Motivational message
"""
            st.session_state.ai_output = ask_ai(final_prompt)
            st.session_state.ai_done = True
            st.session_state.student_data = df.iloc[0].to_dict()

    st.subheader("📊 Prediction Result")
    st.write(df)

    st.subheader("🧠 AI Career Guidance")
    st.success(st.session_state.ai_output)

    plot_radar(
        df["Name"].iloc[0],
        df["Marks"].iloc[0],
        len(str(df["Hobby"].iloc[0]).split(",")),
        len(str(df["Certificates"].iloc[0]).split(","))
    )

# ==========================
# PDF BUTTONS (FIXED)
# ==========================
if "ai_done" in st.session_state:

    if st.button("📄 Generate PDF Report"):
        st.session_state.pdf_file = create_pdf(
            st.session_state.student_data,
            st.session_state.ai_output,
            uploaded_img
        )

    if "pdf_file" in st.session_state:
        st.download_button(
            "⬇ Download Career Report",
            data=st.session_state.pdf_file,
            file_name="career_report.pdf",
            mime="application/pdf"
        )

# ==========================
# RESET BUTTON
# ==========================
if st.button("🔄 Reset AI"):
    st.session_state.clear()
    st.rerun()
