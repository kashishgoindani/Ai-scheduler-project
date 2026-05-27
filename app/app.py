"""
app.py
Intelligent Adaptive Study Planner — Streamlit GUI
Run: streamlit run app/app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "notebooks"))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import label_binarize

# ── Inline StudyEnvironment & QLearningAgent (no external import needed) ──

import random as _random

class StudyEnvironment:
    SUBJECTS = ["Math", "Science", "English", "History", "CS"]

    def __init__(self, hours_needed=None, weakness_scores=None,
                 days_to_deadline=None, session_hours=1.0, max_days=30):
        self.session_hours    = session_hours
        self.max_days         = max_days
        self.hours_needed     = hours_needed     or {s: _random.randint(4,12) for s in self.SUBJECTS}
        self.weakness_scores  = weakness_scores  or {s: _random.uniform(0.2,0.9) for s in self.SUBJECTS}
        self.days_to_deadline = days_to_deadline or {s: _random.randint(5,20) for s in self.SUBJECTS}
        self.action_space_n   = len(self.SUBJECTS)
        self.reset()

    def reset(self):
        self.hours_remaining = {s: float(self.hours_needed[s]) for s in self.SUBJECTS}
        self.current_day     = 1
        self.done            = False
        self.history         = []
        return self._obs()

    def step(self, action):
        subject = self.SUBJECTS[action]
        reward  = 0.0
        if self.hours_remaining[subject] > 0:
            studied = min(self.session_hours, self.hours_remaining[subject])
            self.hours_remaining[subject] -= studied
            urgency = self.weakness_scores[subject] / max(self.days_to_deadline[subject] - self.current_day + 1, 1)
            reward  = studied * (1 + urgency * 2)
        else:
            reward = -0.5
        for s in self.SUBJECTS:
            if self.current_day > self.days_to_deadline[s] and self.hours_remaining[s] > 0:
                reward -= self.hours_remaining[s] * 1.5
        self.history.append({"Day": self.current_day, "Subject": subject,
                             "Hours": self.session_hours, "Reward": round(reward, 3)})
        self.current_day += 1
        if self.current_day > self.max_days or all(h <= 0 for h in self.hours_remaining.values()):
            self.done = True
        return self._obs(), reward, self.done, {}

    def _obs(self):
        obs = [self.hours_remaining[s] for s in self.SUBJECTS]
        obs.append(self.current_day % 7)
        return np.array(obs, dtype=np.float32)


class QLearningAgent:
    def __init__(self, n_actions, alpha=0.1, gamma=0.95,
                 epsilon=1.0, eps_min=0.05, eps_decay=0.995, bins=5):
        self.n_actions = n_actions
        self.alpha     = alpha
        self.gamma     = gamma
        self.epsilon   = epsilon
        self.eps_min   = eps_min
        self.eps_decay = eps_decay
        self.bins      = bins
        self.q_table   = {}

    def _discretise(self, obs):
        return tuple(int(min(v, 20) // (20 / self.bins)) for v in obs)

    def _get_q(self, key):
        if key not in self.q_table:
            self.q_table[key] = np.zeros(self.n_actions)
        return self.q_table[key]

    def choose_action(self, obs):
        if _random.random() < self.epsilon:
            return _random.randrange(self.n_actions)
        return int(np.argmax(self._get_q(self._discretise(obs))))

    def learn(self, obs, action, reward, next_obs, done):
        s  = self._discretise(obs)
        s2 = self._discretise(next_obs)
        q  = self._get_q(s)
        q_next = 0.0 if done else np.max(self._get_q(s2))
        q[action] += self.alpha * (reward + self.gamma * q_next - q[action])
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)


def generate_adaptive_plan(agent, env):
    agent.epsilon = 0.0
    obs = env.reset()
    while not env.done:
        action = agent.choose_action(obs)
        obs, _, done, _ = env.step(action)
    return pd.DataFrame(env.history)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Study Planner",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@300;400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.4rem; font-weight: 700;
        background: linear-gradient(135deg, #6C63FF, #48CAE4);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title { color: #888; font-size: 1rem; margin-bottom: 1.5rem; }

    .metric-card {
        background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
        border: 1px solid #3a3a5e; border-radius: 14px;
        padding: 1.2rem 1.5rem; text-align: center; color: white;
    }
    .metric-card h3 { font-size: 2rem; font-weight: 700; margin: 0; color: #6C63FF; }
    .metric-card p  { font-size: 0.85rem; color: #aaa; margin: 0.3rem 0 0; }

    .section-header {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.3rem; font-weight: 600;
        color: #6C63FF; border-left: 4px solid #6C63FF;
        padding-left: 0.8rem; margin: 1.5rem 0 1rem;
    }
    .badge-high    { background:#ff4757; color:white; padding:3px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
    .badge-medium  { background:#ffa502; color:white; padding:3px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
    .badge-low     { background:#2ed573; color:white; padding:3px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }

    div[data-testid="stSidebar"] { background: #0f0f1a; }
    div[data-testid="stSidebar"] .css-1d391kg { color: white; }
    .stButton > button {
        background: linear-gradient(135deg, #6C63FF, #48CAE4);
        color: white; border: none; border-radius: 10px;
        padding: 0.55rem 1.6rem; font-weight: 600; font-size: 0.95rem;
        transition: transform 0.15s;
    }
    .stButton > button:hover { transform: translateY(-2px); }
    .stTabs [data-baseweb="tab"] { font-family: 'Space Grotesk', sans-serif; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 AI Study Planner")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "🎯 My Study Plan", "📊 ML Models", "📅 Schedule (A*)", "🤖 RL Adaptive", "📈 Analytics"],
        label_visibility="collapsed",
    )
   


# ─────────────────────────────────────────────
# ── HELPER FUNCTIONS ──────────────────────────
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_or_generate_data(n=800):
    np.random.seed(42)
    subjects = ["Math", "Science", "English", "History", "CS"]
    data = {
        "student_id":       np.arange(1, n + 1),
        "age":              np.random.randint(15, 22, n),
        "gender":           np.random.choice(["Male", "Female"], n),
        "study_hours_day":  np.round(np.random.uniform(0.5, 8.0, n), 1),
        "attendance_pct":   np.round(np.random.uniform(50, 100, n), 1),
        "prev_grade":       np.round(np.random.uniform(40, 100, n), 1),
        "sleep_hours":      np.round(np.random.uniform(4, 9, n), 1),
        "extra_activities": np.random.choice([0, 1], n),
        "internet_access":  np.random.choice([0, 1], n, p=[0.2, 0.8]),
        "parental_support": np.random.choice(["Low", "Medium", "High"], n),
        "weak_subject":     np.random.choice(subjects, n),
    }
    df = pd.DataFrame(data)
    df["final_grade"] = (
        0.35 * df["study_hours_day"] * 10
        + 0.25 * df["attendance_pct"]
        + 0.20 * df["prev_grade"]
        + 0.10 * df["sleep_hours"] * 5
        + np.random.normal(0, 5, n)
    ).clip(0, 100).round(1)
    df["performance"] = pd.cut(
        df["final_grade"],
        bins=[0, 50, 65, 80, 100],
        labels=["Poor", "Average", "Good", "Excellent"]
    )
    return df


def prepare_features(df):
    dfc = df.copy()
    for col in ["gender", "parental_support", "weak_subject"]:
        le = LabelEncoder()
        dfc[col] = le.fit_transform(dfc[col].astype(str))
    le_y = LabelEncoder()
    dfc["perf_enc"] = le_y.fit_transform(dfc["performance"].astype(str))
    feat_cols = ["age", "gender", "study_hours_day", "attendance_pct",
                 "prev_grade", "sleep_hours", "extra_activities",
                 "internet_access", "parental_support", "weak_subject"]
    X = dfc[feat_cols].values
    y = dfc["perf_enc"].values
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test, feat_cols, le_y, scaler


@st.cache_resource(show_spinner=False)
def train_all_models(n_samples=800):
    df = load_or_generate_data(n_samples)
    X_train, X_test, y_train, y_test, feat_cols, le_y, scaler = prepare_features(df)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=7, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "kNN":                 KNeighborsClassifier(n_neighbors=7),
    }
    for m in models.values():
        m.fit(X_train, y_train)
    return models, X_train, X_test, y_train, y_test, feat_cols, le_y, scaler


def eval_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "F1-Score":  round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    }
    try:
        classes = np.unique(y_test)
        y_prob  = model.predict_proba(X_test)
        y_bin   = label_binarize(y_test, classes=classes)
        metrics["ROC-AUC"] = round(roc_auc_score(y_bin, y_prob, multi_class="ovr", average="weighted"), 4)
    except Exception:
        metrics["ROC-AUC"] = "N/A"
    return metrics


def urgency(ws, dtd):
    return round(ws * 0.6 + (1 / max(dtd, 1)) * 0.4, 4)


def run_astar(subjects_list, daily_hours=4.0, session=1.0):
    """Lightweight A* / greedy schedule (no external dependency)."""
    remaining = {s["name"]: float(s["hours"]) for s in subjects_list}
    subj_map  = {s["name"]: s for s in subjects_list}
    plan, day, today = [], 1, 0.0
    iterations = 0
    while any(h > 0 for h in remaining.values()) and iterations < 2000:
        iterations += 1
        pending = [(n, h) for n, h in remaining.items() if h > 0]
        if not pending:
            break
        best = max(pending, key=lambda x: urgency(subj_map[x[0]]["weakness"], subj_map[x[0]]["deadline"]))[0]
        if today >= daily_hours:
            day += 1; today = 0.0
        allocated = min(session, remaining[best])
        remaining[best] -= allocated
        plan.append({"Day": day, "Subject": best, "Hours": allocated,
                     "Priority": subj_map[best]["priority"]})
        today += allocated
    return pd.DataFrame(plan)


# ─────────────────────────────────────────────
# ── PAGE: HOME ────────────────────────────────
# ─────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown('<div class="main-title">🧠 Intelligent Adaptive Study Planner</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">AI-powered scheduling using ML · A* Search · Reinforcement Learning</div>', unsafe_allow_html=True)

    df = load_or_generate_data()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><h3>{len(df)}</h3><p>Students</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><h3>{df["performance"].nunique()}</h3><p>Performance Classes</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><h3>4</h3><p>ML Models</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><h3>A*+RL</h3><p>Scheduling AI</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">📂 Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">🎓 Performance Distribution</div>', unsafe_allow_html=True)
        perf_counts = df["performance"].value_counts().reset_index()
        perf_counts.columns = ["Performance", "Count"]
        fig = px.pie(perf_counts, names="Performance", values="Count",
                     color_discrete_sequence=["#6C63FF", "#48CAE4", "#ff6b9d", "#ffa502"],
                     hole=0.4)
        fig.update_layout(margin=dict(t=20, b=20, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">📚 Weak Subject Frequency</div>', unsafe_allow_html=True)
        ws_counts = df["weak_subject"].value_counts().reset_index()
        ws_counts.columns = ["Subject", "Count"]
        fig2 = px.bar(ws_counts, x="Subject", y="Count",
                      color="Count", color_continuous_scale="Viridis")
        fig2.update_layout(margin=dict(t=20, b=20, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-header">📊 Study Hours vs Final Grade</div>', unsafe_allow_html=True)
    fig3 = px.scatter(df, x="study_hours_day", y="final_grade", color="performance",
                      color_discrete_sequence=["#ff4757", "#ffa502", "#6C63FF", "#2ed573"],
                      opacity=0.6, labels={"study_hours_day": "Study Hours/Day", "final_grade": "Final Grade"})
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig3, use_container_width=True)


# ─────────────────────────────────────────────
# ── PAGE: MY STUDY PLAN (Student Input Flow) ──
# ─────────────────────────────────────────────
elif page == "🎯 My Study Plan":
    st.markdown('<div class="main-title">🎯 My Personalised Study Plan</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Enter your details below — AI will automatically detect your weak subjects and build your schedule</div>', unsafe_allow_html=True)

    # ── STEP 1: Student Basic Info ─────────────────────────
    st.markdown('<div class="section-header">👤 Step 1 — Your Basic Information</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    student_name   = c1.text_input("Your Name", placeholder="e.g. Ali Hassan")
    daily_hours    = c2.slider("How many hours can you study per day?", 1.0, 10.0, 4.0, 0.5)
    days_available = c3.number_input("How many days until your exams?", 5, 60, 14)

    # ── STEP 2: Subject-wise Current Grades ───────────────
    st.markdown('<div class="section-header">📝 Step 2 — Enter Your Current Grades (out of 100)</div>', unsafe_allow_html=True)
    st.info("💡 The system will **automatically calculate** which subjects need more attention based on your grades.")

    SUBJECTS = ["Math", "Science", "English", "History", "CS"]
    cols = st.columns(5)
    grades = {}
    for i, subj in enumerate(SUBJECTS):
        with cols[i]:
            grades[subj] = st.number_input(
                f"**{subj}**", min_value=0, max_value=100,
                value=[55, 72, 85, 48, 63][i], key=f"grade_{subj}"
            )

    # ── STEP 3: Exam Deadlines ─────────────────────────────
    st.markdown('<div class="section-header">📅 Step 3 — Days Until Each Subject Exam</div>', unsafe_allow_html=True)
    cols2 = st.columns(5)
    deadlines = {}
    for i, subj in enumerate(SUBJECTS):
        with cols2[i]:
            deadlines[subj] = st.number_input(
                f"{subj} Exam (days)", min_value=1, max_value=60,
                value=[7, 14, 10, 5, 12][i], key=f"dl_{subj}"
            )

    # ── STEP 4: Extra Info ─────────────────────────────────
    st.markdown('<div class="section-header">⚙️ Step 4 — A Little More About You</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    session_size  = c1.select_slider("Study session size (hrs)", [0.5, 1.0, 1.5, 2.0], value=1.0)
    target_grade  = c2.slider("Your target grade (%)", 60, 100, 80)
    parental_sup  = c3.selectbox("Parental Support Level", ["Low", "Medium", "High"])

    # ── GENERATE BUTTON ────────────────────────────────────
    st.markdown("---")
    generate = st.button("🚀 Generate My Personalised Study Plan", use_container_width=True)

    if generate:
        if not student_name.strip():
            st.warning("Please enter your name first!")
            st.stop()

        # ── AUTO-CALCULATE weakness scores from grades ─────
        # weakness = how far grade is from target, normalised 0-1
        weakness_scores = {}
        hours_needed    = {}
        priorities      = {}

        for subj in SUBJECTS:
            gap = max(0, target_grade - grades[subj])           # how much improvement needed
            weakness_scores[subj] = round(min(gap / 100.0, 1.0), 3)

            # More hours needed for weaker subjects
            base_hours = 4
            extra      = weakness_scores[subj] * 10            # up to 10 extra hours
            hours_needed[subj] = round(base_hours + extra, 1)

            # Priority based on weakness + deadline
            urgency_val = weakness_scores[subj] * 0.6 + (1 / max(deadlines[subj], 1)) * 0.4
            if urgency_val > 0.5:
                priorities[subj] = "High"
            elif urgency_val > 0.25:
                priorities[subj] = "Medium"
            else:
                priorities[subj] = "Low"

        # ── RESULTS: Student Profile ───────────────────────
        st.markdown(f'<div class="section-header">👋 Hello, {student_name}! Here is your AI-generated plan</div>', unsafe_allow_html=True)

        # Subject analysis cards
        st.markdown("#### 📊 Subject Analysis")
        card_cols = st.columns(5)
        for i, subj in enumerate(SUBJECTS):
            ws  = weakness_scores[subj]
            gr  = grades[subj]
            pri = priorities[subj]
            color = "#ff4757" if pri == "High" else "#ffa502" if pri == "Medium" else "#2ed573"
            badge = f'<span style="background:{color};color:white;padding:2px 8px;border-radius:12px;font-size:0.75rem;font-weight:700">{pri}</span>'
            card_cols[i].markdown(f"""
            <div class="metric-card">
                <p style="font-size:1rem;font-weight:700;color:#48CAE4;margin-bottom:4px">{subj}</p>
                <h3 style="color:{'#ff4757' if gr < 60 else '#ffa502' if gr < 75 else '#2ed573'}">{gr}</h3>
                <p>Current Grade</p>
                <p>Weakness: <b>{ws:.0%}</b></p>
                {badge}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # ── WEAKNESS BAR CHART ─────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 🎯 Weakness Score per Subject")
            ws_df = pd.DataFrame({
                "Subject":  SUBJECTS,
                "Weakness": [weakness_scores[s] for s in SUBJECTS],
                "Grade":    [grades[s] for s in SUBJECTS],
            }).sort_values("Weakness", ascending=True)
            fig = px.bar(ws_df, x="Weakness", y="Subject", orientation="h",
                         color="Weakness", color_continuous_scale=["#2ed573","#ffa502","#ff4757"],
                         range_color=[0, 1], text="Weakness")
            fig.update_traces(texttemplate="%{text:.0%}", textposition="outside")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              xaxis=dict(range=[0, 1.2]), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### 📚 Hours Allocated per Subject")
            hr_df = pd.DataFrame({
                "Subject": SUBJECTS,
                "Hours":   [hours_needed[s] for s in SUBJECTS],
            })
            fig2 = px.pie(hr_df, names="Subject", values="Hours", hole=0.4,
                          color_discrete_sequence=["#6C63FF","#48CAE4","#ff6b9d","#ffa502","#2ed573"])
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True)

        # ── RUN A* SCHEDULE ────────────────────────────────
        subjects_list = [{
            "name":     s,
            "hours":    hours_needed[s],
            "weakness": weakness_scores[s],
            "deadline": deadlines[s],
            "priority": priorities[s],
        } for s in SUBJECTS]

        plan_df = run_astar(subjects_list, daily_hours, session_size)

        st.markdown("#### 🗓️ Your Day-by-Day Study Schedule")

        # Display as nice day cards
        for day_num in sorted(plan_df["Day"].unique()):
            day_sessions = plan_df[plan_df["Day"] == day_num]
            total_day_hrs = day_sessions["Hours"].sum()
            with st.expander(f"📅 Day {day_num}  —  {total_day_hrs:.1f} hours total", expanded=(day_num <= 3)):
                for _, row in day_sessions.iterrows():
                    pri   = row["Priority"]
                    color = "#ff4757" if pri == "High" else "#ffa502" if pri == "Medium" else "#2ed573"
                    bar   = "█" * int(row["Hours"] * 4)
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:12px;padding:8px 0;border-bottom:1px solid #2a2a3e">'
                        f'<span style="font-weight:700;color:#48CAE4;width:80px">{row["Subject"]}</span>'
                        f'<span style="color:{color};font-family:monospace">{bar}</span>'
                        f'<span style="color:#aaa">{row["Hours"]:.1f} hr</span>'
                        f'<span style="background:{color};color:white;padding:2px 8px;border-radius:10px;font-size:0.72rem;font-weight:700">{pri}</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

        # ── TIMELINE CHART ─────────────────────────────────
        st.markdown("#### 📈 Full Schedule Timeline")
        fig3 = px.bar(plan_df, x="Day", y="Hours", color="Subject", barmode="stack",
                      color_discrete_sequence=["#6C63FF","#48CAE4","#ff6b9d","#ffa502","#2ed573"])
        fig3.add_hline(y=daily_hours, line_dash="dot", line_color="white",
                       annotation_text="Daily Limit", annotation_position="top right")
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

        # ── SUMMARY STATS ──────────────────────────────────
        st.markdown("#### 📋 Plan Summary")
        s1, s2, s3, s4 = st.columns(4)
        s1.markdown(f'<div class="metric-card"><h3>{plan_df["Day"].max()}</h3><p>Total Days</p></div>', unsafe_allow_html=True)
        s2.markdown(f'<div class="metric-card"><h3>{plan_df["Hours"].sum():.1f}h</h3><p>Total Study Hours</p></div>', unsafe_allow_html=True)
        weak_subj = min(weakness_scores, key=lambda x: grades[x])
        s3.markdown(f'<div class="metric-card"><h3>{weak_subj}</h3><p>Most Weak Subject</p></div>', unsafe_allow_html=True)
        strong_subj = max(grades, key=grades.get)
        s4.markdown(f'<div class="metric-card"><h3>{strong_subj}</h3><p>Strongest Subject</p></div>', unsafe_allow_html=True)

        # ── DOWNLOAD ───────────────────────────────────────
        plan_df.insert(0, "Student", student_name)
        csv = plan_df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download My Schedule (CSV)",
            csv,
            f"{student_name.replace(' ','_')}_study_schedule.csv",
            "text/csv",
            use_container_width=True,
        )


# ─────────────────────────────────────────────
# ── PAGE: ML MODELS ───────────────────────────
# ─────────────────────────────────────────────
elif page == "📊 ML Models":
    st.markdown('<div class="main-title">📊 Machine Learning Models</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Train, evaluate, and compare classification models</div>', unsafe_allow_html=True)

    with st.spinner("Training models on student dataset …"):
        models, X_train, X_test, y_train, y_test, feat_cols, le_y, scaler = train_all_models()

    class_names = list(le_y.classes_)

    # ── Metrics table
    st.markdown('<div class="section-header">📋 Model Comparison</div>', unsafe_allow_html=True)
    rows = [{"Model": n, **eval_model(m, X_test, y_test)} for n, m in models.items()]
    results_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False)
    st.dataframe(results_df.style.highlight_max(subset=["Accuracy","Precision","Recall","F1-Score"], color="#d4edda"), use_container_width=True)

    # ── Bar chart
    st.markdown('<div class="section-header">📈 Metric Comparison Chart</div>', unsafe_allow_html=True)
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score"]
    fig = go.Figure()
    colors = ["#6C63FF", "#48CAE4", "#ff6b9d", "#ffa502"]
    for i, metric in enumerate(metrics_to_plot):
        fig.add_trace(go.Bar(name=metric, x=results_df["Model"], y=results_df[metric].astype(float), marker_color=colors[i]))
    fig.update_layout(barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(range=[0, 1.05]), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    # ── Confusion Matrix
    st.markdown('<div class="section-header">🔲 Confusion Matrices</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax = plt.subplots(figsize=(4, 3.5))
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        plt.tight_layout()
        cols[idx % 2].pyplot(fig_cm)
        plt.close(fig_cm)

    # ── Predict for a single student
    st.markdown('<div class="section-header">🔮 Predict Student Performance</div>', unsafe_allow_html=True)
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        study_hrs   = c1.slider("Study Hours/Day",  0.5, 8.0, 3.0, 0.5)
        attendance  = c2.slider("Attendance %",     50,  100, 75)
        prev_grade  = c3.slider("Previous Grade",   40,  100, 65)
        age         = c1.number_input("Age", 15, 25, 18)
        sleep       = c2.slider("Sleep Hours",      4.0, 9.0, 7.0, 0.5)
        gender_inp  = c3.selectbox("Gender", ["Male", "Female"])
        extra       = c1.selectbox("Extra Activities", [0, 1])
        internet    = c2.selectbox("Internet Access", [1, 0])
        parental    = c3.selectbox("Parental Support", ["Low", "Medium", "High"])
        weak_subj   = c1.selectbox("Weak Subject", ["Math", "Science", "English", "History", "CS"])
        model_choice = c2.selectbox("Model", list(models.keys()))
        submitted = st.form_submit_button("Predict Performance")

    if submitted:
        gender_enc  = 1 if gender_inp == "Male" else 0
        parental_enc = {"Low": 1, "Medium": 2, "High": 0}[parental]
        weak_enc    = ["CS", "English", "History", "Math", "Science"].index(weak_subj)
        raw_vec = np.array([[age, gender_enc, study_hrs, attendance, prev_grade,
                             sleep, extra, internet, parental_enc, weak_enc]], dtype=float)
        scaled_vec = scaler.transform(raw_vec)
        chosen_model = models[model_choice]
        pred_enc = chosen_model.predict(scaled_vec)[0]
        pred_label = le_y.inverse_transform([pred_enc])[0]
        confidence = max(chosen_model.predict_proba(scaled_vec)[0]) * 100

        colour = {"Excellent": "🟢", "Good": "🔵", "Average": "🟡", "Poor": "🔴"}.get(pred_label, "⚪")
        st.success(f"{colour} **Predicted Performance: {pred_label}** — Confidence: {confidence:.1f}%")


# ─────────────────────────────────────────────
# ── PAGE: A* SCHEDULE ─────────────────────────
# ─────────────────────────────────────────────
elif page == "📅 Schedule (A*)":
    st.markdown('<div class="main-title">📅 A* Optimised Schedule</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Heuristic search generates your personalised study plan</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">⚙️ Configure Subjects</div>', unsafe_allow_html=True)

    default_subjects = [
        {"name": "Math",    "hours": 10, "weakness": 0.85, "deadline": 7,  "priority": "High"},
        {"name": "Science", "hours": 8,  "weakness": 0.60, "deadline": 14, "priority": "Medium"},
        {"name": "English", "hours": 5,  "weakness": 0.30, "deadline": 10, "priority": "Low"},
        {"name": "History", "hours": 6,  "weakness": 0.75, "deadline": 5,  "priority": "High"},
        {"name": "CS",      "hours": 9,  "weakness": 0.50, "deadline": 12, "priority": "Medium"},
    ]

    subjects_list = []
    for s in default_subjects:
        with st.expander(f"📖 {s['name']}", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            hours    = c1.number_input("Hours Needed", 1, 20, s["hours"], key=f"h_{s['name']}")
            weakness = c2.slider("Weakness Score", 0.0, 1.0, s["weakness"], 0.05, key=f"w_{s['name']}")
            deadline = c3.number_input("Days to Exam", 1, 30, s["deadline"], key=f"d_{s['name']}")
            priority = c4.selectbox("Priority", ["High", "Medium", "Low"],
                                    index=["High", "Medium", "Low"].index(s["priority"]),
                                    key=f"p_{s['name']}")
        subjects_list.append({"name": s["name"], "hours": hours, "weakness": weakness,
                              "deadline": deadline, "priority": priority})

    daily_hours = st.slider("Daily Study Hours Available", 2.0, 10.0, 4.0, 0.5)
    session_sz  = st.select_slider("Session Size (hours)", [0.5, 1.0, 1.5, 2.0], value=1.0)

    if st.button("🚀 Generate A* Schedule"):
        with st.spinner("Running A* optimised search …"):
            plan_df = run_astar(subjects_list, daily_hours, session_sz)

        st.success(f"✅ Schedule generated! {plan_df['Day'].max()} days · {plan_df['Hours'].sum():.1f} total hours")

        st.markdown('<div class="section-header">📋 Schedule Table</div>', unsafe_allow_html=True)
        st.dataframe(plan_df, use_container_width=True)

        # Hours per subject bar
        st.markdown('<div class="section-header">📊 Hours Allocated per Subject</div>', unsafe_allow_html=True)
        subj_hrs = plan_df.groupby("Subject")["Hours"].sum().reset_index()
        fig = px.bar(subj_hrs, x="Subject", y="Hours",
                     color="Subject", color_discrete_sequence=["#6C63FF", "#48CAE4", "#ff6b9d", "#ffa502", "#2ed573"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        # Timeline
        st.markdown('<div class="section-header">🗓️ Study Timeline</div>', unsafe_allow_html=True)
        fig2 = px.bar(plan_df, x="Day", y="Hours", color="Subject", barmode="stack",
                      color_discrete_sequence=["#6C63FF", "#48CAE4", "#ff6b9d", "#ffa502", "#2ed573"])
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

        # Urgency radar
        st.markdown('<div class="section-header">🎯 Subject Urgency Radar</div>', unsafe_allow_html=True)
        urg_data = [{"Subject": s["name"],
                     "Urgency": urgency(s["weakness"], s["deadline"])} for s in subjects_list]
        urg_df = pd.DataFrame(urg_data)
        fig3 = go.Figure(go.Scatterpolar(
            r=urg_df["Urgency"].tolist() + [urg_df["Urgency"].iloc[0]],
            theta=urg_df["Subject"].tolist() + [urg_df["Subject"].iloc[0]],
            fill="toself", line_color="#6C63FF", fillcolor="rgba(108,99,255,0.2)"
        ))
        fig3.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                           paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

        csv = plan_df.to_csv(index=False).encode()
        st.download_button("⬇️ Download Schedule CSV", csv, "astar_schedule.csv", "text/csv")


# ─────────────────────────────────────────────
# ── PAGE: RL ADAPTIVE ─────────────────────────
# ─────────────────────────────────────────────
elif page == "🤖 RL Adaptive":
    st.markdown('<div class="main-title">🤖 Reinforcement Learning Scheduler</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Q-Learning agent adapts the plan based on your progress</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">⚙️ RL Configuration</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    n_episodes  = c1.slider("Training Episodes", 100, 1000, 300, 50)
    session_hrs = c2.slider("Session Size (hrs)", 0.5, 2.0, 1.0, 0.5)
    max_days    = c3.slider("Max Days", 14, 60, 30)

    st.markdown('<div class="section-header">📚 Subject Setup</div>', unsafe_allow_html=True)
    subjects_rl = ["Math", "Science", "English", "History", "CS"]
    hours_need, weak_sc, days_dl = {}, {}, {}
    cols = st.columns(5)
    for i, s in enumerate(subjects_rl):
        with cols[i]:
            st.markdown(f"**{s}**")
            hours_need[s] = st.number_input("Hours", 1, 15, [10,8,5,6,9][i], key=f"rl_h_{s}")
            weak_sc[s]    = st.slider("Weakness", 0.0, 1.0, [0.85,0.60,0.30,0.75,0.50][i], 0.05, key=f"rl_w_{s}")
            days_dl[s]    = st.number_input("Days to Exam", 1, 30, [7,14,10,5,12][i], key=f"rl_d_{s}")

    if st.button("🎮 Train RL Agent & Generate Plan"):
        env = StudyEnvironment(
            hours_needed=hours_need,
            weakness_scores=weak_sc,
            days_to_deadline=days_dl,
            session_hours=session_hrs,
            max_days=max_days,
        )

        progress_bar = st.progress(0, text="Training Q-Learning agent …")
        agent = QLearningAgent(n_actions=env.action_space_n)
        rewards_log = []

        for ep in range(1, n_episodes + 1):
            obs = env.reset()
            while not env.done:
                action = agent.choose_action(obs)
                next_obs, r, done, _ = env.step(action)
                agent.learn(obs, action, r, next_obs, done)
                obs = next_obs
            rewards_log.append(sum(h["Reward"] for h in env.history))
            progress_bar.progress(ep / n_episodes, text=f"Episode {ep}/{n_episodes}  ε={agent.epsilon:.3f}")

        progress_bar.empty()
        st.success("✅ Agent trained successfully!")

        # Reward curve
        st.markdown('<div class="section-header">📈 Training Reward Curve</div>', unsafe_allow_html=True)
        reward_df = pd.DataFrame({"Episode": range(1, len(rewards_log)+1), "Reward": rewards_log})
        reward_df["Smoothed"] = reward_df["Reward"].rolling(max(1, n_episodes//20)).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=reward_df["Episode"], y=reward_df["Reward"],
                                 mode="lines", opacity=0.3, name="Episode Reward", line=dict(color="#6C63FF")))
        fig.add_trace(go.Scatter(x=reward_df["Episode"], y=reward_df["Smoothed"],
                                 mode="lines", name="Smoothed", line=dict(color="#6C63FF", width=3)))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        # Generate plan
        plan_df = generate_adaptive_plan(agent, env)
        st.markdown('<div class="section-header">📋 Adaptive Schedule</div>', unsafe_allow_html=True)
        st.dataframe(plan_df, use_container_width=True)

        # Distribution
        subject_dist = plan_df.groupby("Subject")["Hours"].sum().reset_index()
        fig2 = px.pie(subject_dist, names="Subject", values="Hours", hole=0.4,
                      color_discrete_sequence=["#6C63FF","#48CAE4","#ff6b9d","#ffa502","#2ed573"])
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

        csv = plan_df.to_csv(index=False).encode()
        st.download_button("⬇️ Download RL Schedule", csv, "rl_schedule.csv", "text/csv")


# ─────────────────────────────────────────────
# ── PAGE: ANALYTICS ───────────────────────────
# ─────────────────────────────────────────────
elif page == "📈 Analytics":
    st.markdown('<div class="main-title">📈 Study Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Visualise performance trends and study insights</div>', unsafe_allow_html=True)

    df = load_or_generate_data()

    # KPIs
    st.markdown('<div class="section-header">📊 Key Insights</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><h3>{df["final_grade"].mean():.1f}</h3><p>Avg Final Grade</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><h3>{df["study_hours_day"].mean():.1f}h</h3><p>Avg Study Hours/Day</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><h3>{df["attendance_pct"].mean():.0f}%</h3><p>Avg Attendance</p></div>', unsafe_allow_html=True)
    with c4:
        excellent_pct = (df["performance"] == "Excellent").mean() * 100
        st.markdown(f'<div class="metric-card"><h3>{excellent_pct:.0f}%</h3><p>Excellent Students</p></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">📉 Grade Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(df, x="final_grade", nbins=30, color_discrete_sequence=["#6C63FF"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">😴 Sleep vs Grade</div>', unsafe_allow_html=True)
        fig2 = px.scatter(df, x="sleep_hours", y="final_grade", color="performance",
                          color_discrete_sequence=["#ff4757","#ffa502","#6C63FF","#2ed573"], opacity=0.5)
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-header">🔗 Feature Correlation Heatmap</div>', unsafe_allow_html=True)
    num_df = df[["age","study_hours_day","attendance_pct","prev_grade","sleep_hours","final_grade"]].dropna()
    corr = num_df.corr()
    fig3 = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns,
                                colorscale="RdBu", zmid=0, text=corr.round(2).values,
                                texttemplate="%{text}"))
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown('<div class="section-header">📚 Avg Grade by Weak Subject</div>', unsafe_allow_html=True)
    subj_grade = df.groupby("weak_subject")["final_grade"].mean().reset_index()
    fig4 = px.bar(subj_grade, x="weak_subject", y="final_grade",
                  color="final_grade", color_continuous_scale="Viridis",
                  labels={"weak_subject": "Weak Subject", "final_grade": "Avg Final Grade"})
    fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig4, use_container_width=True)

    st.markdown('<div class="section-header">👨‍👩 Performance by Gender</div>', unsafe_allow_html=True)
    gender_perf = df.groupby(["gender","performance"]).size().reset_index(name="Count")
    fig5 = px.bar(gender_perf, x="performance", y="Count", color="gender", barmode="group",
                  color_discrete_sequence=["#6C63FF","#ff6b9d"])
    fig5.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig5, use_container_width=True)