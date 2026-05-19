import os

# Auto-train if models don't exist
if not os.path.exists("models/placement_model.pkl"):
    import pandas as pd
    import numpy as np
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.preprocessing import LabelEncoder

    df = pd.read_csv("student_placement_prediction_dataset_2026.csv")
    df = df.dropna()

    label_encoders = {}
    for col in ['gender', 'stream']:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

    salary_col = 'salary_package_lpa'
    target_col = 'placement_status'

    X = df.drop([target_col, salary_col], axis=1)
    y = df[target_col]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    df_salary = df[df[target_col] == 1].copy()
    X_sal = df_salary[feature_names]
    y_sal = df_salary[salary_col]
    X_train_sal, X_test_sal, y_train_sal, y_test_sal = train_test_split(X_sal, y_sal, test_size=0.2, random_state=42)
    model_salary = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    model_salary.fit(X_train_sal, y_train_sal)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/placement_model.pkl")
    joblib.dump(model_salary, "models/salary_model.pkl")
    joblib.dump(feature_names, "models/features.pkl")
    joblib.dump(label_encoders, "models/label_encoders.pkl")


import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="AI Placement Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
        font-family: 'Inter', sans-serif;
        color: #e2e8f0;
    }

    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.95) !important;
        border-right: 1px solid rgba(99, 102, 241, 0.3);
    }

    .hero-card {
        background: linear-gradient(135deg, #1e3a8a, #4f46e5, #06b6d4);
        padding: 40px 30px;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 20px 60px rgba(79, 70, 229, 0.3);
    }

    .hero-card h1 {
        font-size: 2.8rem;
        font-weight: 700;
        color: white;
        margin: 0;
    }

    .hero-card p {
        color: rgba(255,255,255,0.85);
        font-size: 1.1rem;
        margin-top: 10px;
    }

    .metric-card {
        background: rgba(30, 41, 59, 0.9);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 16px;
        padding: 24px 20px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        transition: transform 0.2s;
    }

    .metric-card:hover { transform: translateY(-3px); }

    .metric-label {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 2.4rem;
        font-weight: 700;
        line-height: 1.1;
    }

    .metric-sub {
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 4px;
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 28px 0 14px 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .roadmap-item {
        background: rgba(30, 41, 59, 0.7);
        border-left: 4px solid;
        border-radius: 0 12px 12px 0;
        padding: 14px 18px;
        margin-bottom: 10px;
        font-size: 0.95rem;
    }

    .roadmap-good  { border-color: #22c55e; }
    .roadmap-warn  { border-color: #f59e0b; }
    .roadmap-error { border-color: #ef4444; }

    .stButton > button {
        background: linear-gradient(90deg, #4f46e5, #06b6d4) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 14px 32px !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        width: 100% !important;
        box-shadow: 0 4px 20px rgba(79,70,229,0.4) !important;
        transition: all 0.2s !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(79,70,229,0.6) !important;
    }

    .stSlider > div { color: #e2e8f0; }

    label { color: #cbd5e1 !important; font-weight: 500 !important; }

    .stSelectbox > div > div { background: rgba(30,41,59,0.9) !important; color: #e2e8f0 !important; }

    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextInput"] input {
        background: rgba(30,41,59,0.9) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(99,102,241,0.4) !important;
        border-radius: 8px !important;
    }

    .stAlert { border-radius: 12px !important; }

    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# LOAD MODELS (cached)
# ─────────────────────────────────────────
@st.cache_resource
def load_models():
    model          = joblib.load("models/placement_model.pkl")
    model_salary   = joblib.load("models/salary_model.pkl")
    features       = joblib.load("models/features.pkl")
    label_encoders = joblib.load("models/label_encoders.pkl")
    return model, model_salary, features, label_encoders

try:
    model, model_salary, features, label_encoders = load_models()
except FileNotFoundError:
    st.error("❌ Model files not found. Please run `python train_model.py` first.")
    st.stop()


# ─────────────────────────────────────────
# SIDEBAR — ABOUT
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 About This Tool")
    st.markdown("""
    This AI-powered predictor uses **Random Forest** models trained on 2,000 student records to:
    - 🎯 Predict placement probability
    - 💰 Estimate expected salary
    - 🗺️ Generate a personalized roadmap

    **Accuracy:** ~64% placement model  
    **Salary R²:** ~0.75
    """)
    st.divider()
    st.markdown("### 📌 Tips for Better Results")
    st.markdown("""
    - Be honest with your inputs
    - CGPA above 7.5 greatly helps
    - Projects + Internships = big boost
    - Reduce backlogs to zero
    """)
    st.divider()
    st.markdown("Made with ❤️ using Streamlit + scikit-learn")


# ─────────────────────────────────────────
# HERO SECTION
# ─────────────────────────────────────────
st.markdown("""
<div class="hero-card">
  <h1>🎓 AI College Placement Predictor</h1>
  <p>Enter your academic & skill details below — get your placement probability, expected salary, and a personalised roadmap instantly.</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# INPUT SECTION
# ─────────────────────────────────────────
st.markdown('<div class="section-title">📋 Student Profile</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**🎓 Academics**")
    cgpa            = st.slider("CGPA",                   4.0, 10.0, 7.0, 0.1)
    tenth_percent   = st.slider("10th Percentage (%)",   50.0, 100.0, 75.0, 0.5)
    twelfth_percent = st.slider("12th Percentage (%)",   50.0, 100.0, 72.0, 0.5)
    backlogs        = st.number_input("Backlogs",          0, 10, 0)

with col2:
    st.markdown("**💼 Experience & Projects**")
    internships   = st.number_input("Internships",         0, 10, 1)
    projects      = st.number_input("Projects",            0, 15, 2)
    certifications= st.number_input("Certifications",      0, 20, 1)

with col3:
    st.markdown("**🧠 Skills & Profile**")
    mock_score = st.slider("Mock Interview Score (0-10)", 0.0, 10.0, 5.0, 0.1)
    skills     = st.slider("Skills Score (DSA/Dev/ML)",  0,   10,  5)
    gender     = st.selectbox("Gender",   ["Male", "Female"])
    stream     = st.selectbox("Branch",   ["CSE", "ECE", "ME", "CE", "EE"])


# ─────────────────────────────────────────
# BUILD INPUT DATAFRAME
# ─────────────────────────────────────────
def encode_input(gender, stream, label_encoders):
    g = label_encoders['gender'].transform([gender])[0]
    s = label_encoders['stream'].transform([stream])[0]
    return g, s

g_enc, s_enc = encode_input(gender, stream, label_encoders)

input_dict = {
    'cgpa':                 cgpa,
    'internships':          internships,
    'projects':             projects,
    'mock_interview_score': mock_score,
    'backlogs':             backlogs,
    'skills_score':         skills,
    'certifications':       certifications,
    'tenth_percent':        tenth_percent,
    'twelfth_percent':      twelfth_percent,
    'gender':               g_enc,
    'stream':               s_enc,
}

input_df = pd.DataFrame([input_dict]).reindex(columns=features, fill_value=0)


# ─────────────────────────────────────────
# PREDICT BUTTON
# ─────────────────────────────────────────
st.markdown("")
predict_btn = st.button("🚀 Predict My Placement Chances", use_container_width=True)

if predict_btn:
    probs  = model.predict_proba(input_df)[0]
    prob   = probs[1]
    salary = model_salary.predict(input_df)[0]

    prob_pct = round(prob * 100, 1)
    salary   = max(2.5, round(salary, 2))

    # Colour coding
    if prob > 0.70:
        prob_color  = "#22c55e"
        status_icon = "🔥"
        status_text = "High Placement Chances"
    elif prob > 0.45:
        prob_color  = "#f59e0b"
        status_icon = "⚡"
        status_text = "Moderate Placement Chances"
    else:
        prob_color  = "#ef4444"
        status_icon = "⚠️"
        status_text = "Low Placement Chances — Needs Improvement"

    # ── METRIC CARDS ──────────────────────────────────────
    st.markdown('<div class="section-title">📊 Prediction Results</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Placement Probability</div>
            <div class="metric-value" style="color:{prob_color}">{prob_pct}%</div>
            <div class="metric-sub">{status_icon} {status_text}</div>
        </div>""", unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Expected Salary</div>
            <div class="metric-value" style="color:#38bdf8">₹{salary} LPA</div>
            <div class="metric-sub">If placed</div>
        </div>""", unsafe_allow_html=True)

    with m3:
        profile_score = round((cgpa/10*30) + (min(internships,3)/3*20) + (min(projects,5)/5*15) + (mock_score/10*20) + (skills/10*15) - (backlogs*5), 1)
        profile_score = max(0, min(100, profile_score))
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Profile Score</div>
            <div class="metric-value" style="color:#a78bfa">{profile_score}/100</div>
            <div class="metric-sub">Overall strength</div>
        </div>""", unsafe_allow_html=True)

    with m4:
        not_placed_pct = round(probs[0]*100, 1)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Risk Factor</div>
            <div class="metric-value" style="color:#f87171">{not_placed_pct}%</div>
            <div class="metric-sub">Chance of not placed</div>
        </div>""", unsafe_allow_html=True)

    # ── CHARTS ──────────────────────────────────────────
    st.markdown("")
    ch1, ch2 = st.columns(2)

    with ch1:
        st.markdown('<div class="section-title">📈 Placement Probability Gauge</div>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 36, "color": "white"}},
            title={"text": "Placement Chance", "font": {"color": "#94a3b8", "size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": prob_color},
                "bgcolor": "rgba(30,41,59,0.8)",
                "steps": [
                    {"range": [0, 45],  "color": "rgba(239,68,68,0.2)"},
                    {"range": [45, 70], "color": "rgba(245,158,11,0.2)"},
                    {"range": [70, 100],"color": "rgba(34,197,94,0.2)"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 3},
                    "thickness": 0.8,
                    "value": prob_pct
                },
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor ="rgba(0,0,0,0)",
            font={"color": "white"},
            height=280,
            margin=dict(t=30, b=10, l=20, r=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with ch2:
        st.markdown('<div class="section-title">📊 Placement Breakdown</div>', unsafe_allow_html=True)
        fig_bar = go.Figure(go.Bar(
            x=["Not Placed", "Placed"],
            y=[probs[0]*100, probs[1]*100],
            marker_color=["#ef4444", "#22c55e"],
            text=[f"{probs[0]*100:.1f}%", f"{probs[1]*100:.1f}%"],
            textposition="outside",
            textfont={"color": "white", "size": 14}
        ))
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor ="rgba(15,23,42,0.6)",
            font={"color": "white"},
            yaxis={"title": "Probability (%)", "range": [0, 115], "gridcolor": "rgba(148,163,184,0.1)"},
            xaxis={"gridcolor": "rgba(148,163,184,0.1)"},
            height=280,
            margin=dict(t=30, b=10, l=20, r=20),
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── FEATURE IMPORTANCE ──────────────────────────────
    st.markdown('<div class="section-title">🔍 Feature Importance (What Matters Most)</div>', unsafe_allow_html=True)

    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
    fig_imp = go.Figure(go.Bar(
        x=importances.values * 100,
        y=importances.index,
        orientation='h',
        marker_color='rgba(99,102,241,0.8)',
        marker_line_color='rgba(99,102,241,1)',
        marker_line_width=1,
        text=[f"{v:.1f}%" for v in importances.values * 100],
        textposition="outside",
        textfont={"color": "white"}
    ))
    fig_imp.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(15,23,42,0.6)",
        font={"color": "white"},
        xaxis={"title": "Importance (%)", "gridcolor": "rgba(148,163,184,0.1)"},
        yaxis={"gridcolor": "rgba(148,163,184,0.1)"},
        height=340,
        margin=dict(t=10, b=10, l=20, r=60)
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    # ── SPIDER / RADAR CHART ────────────────────────────
    st.markdown('<div class="section-title">🕸️ Your Skill Radar</div>', unsafe_allow_html=True)

    categories  = ['CGPA', 'Internships', 'Projects', 'Mock Score', 'Skills', 'Certifications']
    user_vals   = [cgpa/10, min(internships,5)/5, min(projects,8)/8, mock_score/10, skills/10, min(certifications,6)/6]
    ideal_vals  = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(r=ideal_vals + [ideal_vals[0]], theta=categories + [categories[0]],
        fill='toself', name='Ideal Profile',
        line_color='rgba(34,197,94,0.8)', fillcolor='rgba(34,197,94,0.1)'))
    fig_radar.add_trace(go.Scatterpolar(r=user_vals + [user_vals[0]], theta=categories + [categories[0]],
        fill='toself', name='Your Profile',
        line_color='rgba(99,102,241,0.9)', fillcolor='rgba(99,102,241,0.2)'))

    fig_radar.update_layout(
        polar=dict(
            bgcolor='rgba(15,23,42,0.6)',
            radialaxis=dict(visible=True, range=[0, 1], gridcolor='rgba(148,163,184,0.2)', color='#94a3b8'),
            angularaxis=dict(gridcolor='rgba(148,163,184,0.2)', color='#e2e8f0')
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        legend=dict(bgcolor="rgba(30,41,59,0.8)", bordercolor="rgba(99,102,241,0.4)"),
        height=380,
        margin=dict(t=30, b=10, l=60, r=60)
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # ── PERSONALISED ROADMAP ─────────────────────────────
    st.markdown('<div class="section-title">🗺️ Personalised Improvement Roadmap</div>', unsafe_allow_html=True)

    roadmap = []

    if cgpa >= 8.5:
        roadmap.append(("good", "⭐ Excellent CGPA! You're well above the 7.5 benchmark."))
    elif cgpa >= 7.5:
        roadmap.append(("good", "✅ Good CGPA. Try pushing it above 8.0 for premium companies."))
    elif cgpa >= 7.0:
        roadmap.append(("warn", "📘 CGPA is decent but aim for 7.5+. Focus on theory subjects."))
    else:
        roadmap.append(("error", "🚨 CGPA is low (<7.0). Prioritise academics — many companies filter at 7.0."))

    if backlogs == 0:
        roadmap.append(("good", "✅ No backlogs — great! Most companies require a clean record."))
    elif backlogs <= 2:
        roadmap.append(("warn", f"⚠️ {backlogs} backlog(s) detected. Clear them ASAP before placements."))
    else:
        roadmap.append(("error", f"🚨 {backlogs} backlogs is a serious red flag. Many companies auto-reject. Clear them immediately."))

    if internships >= 2:
        roadmap.append(("good", "✅ Strong internship experience. Mention key projects from each."))
    elif internships == 1:
        roadmap.append(("warn", "💼 1 internship done — good start! Try to get 1 more (or a strong open-source contribution)."))
    else:
        roadmap.append(("error", "🚨 No internships. Apply to AICTE, SIH, or company internships on Internshala/LinkedIn ASAP."))

    if projects >= 4:
        roadmap.append(("good", "✅ Impressive project portfolio. Ensure each is on GitHub with a live demo."))
    elif projects >= 2:
        roadmap.append(("warn", "📂 Good start with projects. Add 2 more — one full-stack, one ML or domain-specific."))
    else:
        roadmap.append(("error", "🚨 Too few projects. Build at least 3 projects and deploy them before placements."))

    if skills >= 7:
        roadmap.append(("good", "💻 Strong skill set! Dive into system design and advanced topics."))
    elif skills >= 5:
        roadmap.append(("warn", "💻 Average skill level. Focus on DSA (LeetCode 100 problems) + one framework deeply."))
    else:
        roadmap.append(("error", "🚨 Low skill score. Start DSA from scratch + pick Python/Java + one web/ML framework now."))

    if mock_score >= 7:
        roadmap.append(("good", "🧠 Excellent interview confidence. Practice HR + system design rounds now."))
    elif mock_score >= 5:
        roadmap.append(("warn", "🧠 Average mock score. Do 3+ mock interviews per week on Pramp or InterviewBit."))
    else:
        roadmap.append(("error", "🚨 Low mock score. This will hurt in interviews. Join a peer-mock group and practice daily."))

    if certifications >= 3:
        roadmap.append(("good", "🏆 Good number of certifications! Ensure they're from reputed platforms (Coursera/Google)."))
    elif certifications >= 1:
        roadmap.append(("warn", "📜 A few certifications. Add 2 more from NPTEL, Google, or AWS to boost credibility."))
    else:
        roadmap.append(("error", "📜 No certifications. Get at least 2-3 from Coursera/NPTEL. They matter for shortlisting."))

    for level, text in roadmap:
        css_class = {"good": "roadmap-good", "warn": "roadmap-warn", "error": "roadmap-error"}[level]
        st.markdown(f'<div class="roadmap-item {css_class}">{text}</div>', unsafe_allow_html=True)

    # ── FINAL AI VERDICT ────────────────────────────────
    st.markdown('<div class="section-title">🤖 AI Verdict</div>', unsafe_allow_html=True)

    good_count  = sum(1 for l, _ in roadmap if l == "good")
    error_count = sum(1 for l, _ in roadmap if l == "error")

    if error_count == 0 and good_count >= 5:
        verdict = "🏆 Outstanding profile! You're ready for top-tier placements. Focus on mock interviews and competitive programming to crack dream companies."
        vcolor  = "#22c55e"
    elif error_count <= 1:
        verdict = f"⚡ Solid profile with minor gaps. Fix the {error_count} critical area(s) above and you'll be well-positioned for good placements."
        vcolor  = "#f59e0b"
    elif error_count <= 3:
        verdict = f"📈 You have {error_count} critical issues to fix. Dedicate 3-4 months to addressing the red areas above — the improvement will be dramatic."
        vcolor  = "#f97316"
    else:
        verdict = "🚨 Multiple critical gaps detected. Don't panic — with a focused 6-month plan tackling all red areas, you can turn this around completely."
        vcolor  = "#ef4444"

    st.markdown(f"""
    <div style="
        background: rgba(30,41,59,0.9);
        border: 1px solid {vcolor};
        border-radius: 16px;
        padding: 24px;
        margin-top: 8px;
        font-size: 1.05rem;
        color: {vcolor};
        font-weight: 600;
        box-shadow: 0 0 20px {vcolor}33;
    ">
        {verdict}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

else:
    # ── PLACEHOLDER STATE ───────────────────────────────
    st.markdown("""
    <div style="
        background: rgba(30,41,59,0.6);
        border: 1px dashed rgba(99,102,241,0.4);
        border-radius: 16px;
        padding: 50px;
        text-align: center;
        margin-top: 20px;
        color: #64748b;
    ">
        <div style="font-size: 3rem">🎯</div>
        <h3 style="color: #94a3b8; margin-top: 10px;">Fill in your details above and click Predict</h3>
        <p>You'll get your placement probability, expected salary, radar chart, and a personalised roadmap.</p>
    </div>
    """, unsafe_allow_html=True)
