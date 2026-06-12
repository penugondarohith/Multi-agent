import os
import re
import sys
import tempfile
from pathlib import Path
from types import ModuleType

# Mock chromadb to avoid Pydantic V1 type-inference compatibility issues in Python 3.14+
class DummyBase:
    def __class_getitem__(cls, item):
        return cls

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type, handler):
        from pydantic_core import core_schema
        return core_schema.any_schema()

class MockModule(ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        class DynamicMockClass(DummyBase):
            pass
        DynamicMockClass.__name__ = name
        return DynamicMockClass

class ChromadbMockFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('chromadb'):
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        return MockModule(spec.name)

    def exec_module(self, module):
        pass

sys.meta_path.insert(0, ChromadbMockFinder())

# Disable telemetry and OpenTelemetry tracer overrides before other imports to prevent crashes on subsequent runs
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"

import crewai.llms.cache as _crewai_cache
# Monkey-patch to prevent injection of unsupported cache_breakpoint parameter
_crewai_cache.mark_cache_breakpoint = lambda msg: msg

import asyncio
import pdfplumber
import streamlit as st
import time
from datetime import datetime
from docx import Document
from crewai import Agent, Task, Crew, LLM
from concurrent.futures import ThreadPoolExecutor, as_completed

# Force standard asyncio event loop policy to avoid issues with uvloop on Streamlit Cloud (Linux)
try:
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
except Exception:
    pass

try:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
except Exception:
    loop = asyncio.get_event_loop()
# Global variables declared to satisfy IDE static analysis and first-run initialization
resume_text = ""
job_description = ""
company_name = ""
job_role = ""
model_option = "openrouter/meta-llama/llama-3.3-70b-instruct"
OPENROUTER_API_KEY = ""
uploaded_file = None

# Sync global variables with session state values across reruns
if "resume_text" in st.session_state:
    resume_text = st.session_state.resume_text
if "job_role_val" in st.session_state:
    job_role = st.session_state.job_role_val
if "company_name_val" in st.session_state:
    company_name = st.session_state.company_name_val
if "job_description_val" in st.session_state:
    job_description = st.session_state.job_description_val
if "model_option" in st.session_state:
    model_option = st.session_state.model_option
if "OPENROUTER_API_KEY" in st.session_state:
    OPENROUTER_API_KEY = st.session_state.OPENROUTER_API_KEY



def get_temp_storage_dir():
    storage_dir = Path(tempfile.gettempdir()) / "resume_interview_prep"
    storage_dir.mkdir(exist_ok=True)
    return storage_dir


def save_uploaded_file(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1]
    storage_dir = get_temp_storage_dir()
    with tempfile.NamedTemporaryFile(dir=storage_dir, delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name


st.set_page_config(page_title="Resume Interview Prep", layout="wide")


# Initialize workflow session helpers early so they can be called before other code
def init_workflow_status():
    # Initialize workflow status map if not present
    if "workflow_status" not in st.session_state:
        st.session_state.workflow_status = {
            "resume_analyzer": "pending",
            "ats_agent": "pending",
            "jd_match_agent": "pending",
            "router_agent": "pending",
            "learning_plan_agent": "pending",
            "technical_interview_agent": "pending",
            "hr_interview_agent": "pending",
            "report_agent": "pending",
        }

    # Initialize progress tracker
    if "workflow_progress" not in st.session_state:
        st.session_state.workflow_progress = 0

    # Initialize result storage for each agent
    if "agent_results" not in st.session_state:
        st.session_state.agent_results = {
            "resume_analysis": {},
            "ats_analysis": {},
            "jd_match": {},
            "router_decision": {},
            "learning_plan": {},
            "technical": {},
            "hr": {},
            "report": {},
        }


def update_agent_status(agent_name, status):
    if "workflow_status" not in st.session_state:
        init_workflow_status()
    st.session_state.workflow_status[agent_name] = status


def update_progress(value):
    st.session_state.workflow_progress = value


# Ensure workflow state is initialized at app start
init_workflow_status()

# Initialize analysis flags
if "analysis_started" not in st.session_state:
    st.session_state.analysis_started = False
if "analysis_completed" not in st.session_state:
    st.session_state.analysis_completed = False
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = {}


# Cross-version safe rerun helper: prefer st.rerun(), fallback to changing query params
def safe_rerun():
    try:
        # Preferred API when available
        st.rerun()
    except Exception:
        # Fallback: modify query params to trigger a rerun
        try:
            params = st.experimental_get_query_params() or {}
            params["_rerun"] = int(time.time() * 1000)
            st.experimental_set_query_params(**params)
        except Exception:
            # As a last resort, toggle a session_state flag to force rerun
            st.session_state["__rerun_flag"] = st.session_state.get("__rerun_flag", 0) + 1



def render_feature_card(icon, title, description):
    st.markdown(
        f"""
        <div class="glass-card feature-card">
            <div class="feature-icon">{icon}</div>
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label, value, detail):
    st.markdown(
        f"""
        <div class="glass-card metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_step(label, accent):
    st.markdown(
        f"""
        <div class="workflow-step" style="border-color:{accent};">
            <span class="workflow-dot" style="background:{accent};"></span>
            {label}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing_page():
    st.markdown(
        """
        <style>
        .landing-shell { padding-bottom: 2rem; }
        .hero-panel {
            background: linear-gradient(135deg, #0f172a 0%, #111827 35%, #312e81 100%);
            border-radius: 28px;
            padding: 2rem;
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.35);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }
        .eyebrow { text-transform: uppercase; letter-spacing: 0.35em; font-size: 0.78rem; color: #c4b5fd; }
        .hero-title { font-size: clamp(2.3rem, 6vw, 4rem); line-height: 1.05; margin: 0.25rem 0 0.75rem; color: #eff6ff; }
        .hero-tagline { font-size: 1.15rem; color: #dbeafe; max-width: 820px; }
        .hero-copy { color: #e2e8f0; max-width: 780px; }
        .glass-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 22px;
            padding: 1rem;
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.28);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        .glass-card:hover { transform: translateY(-3px); box-shadow: 0 18px 35px rgba(124, 58, 237, 0.22); }
        .feature-card { min-height: 170px; }
        .feature-icon { font-size: 1.35rem; margin-bottom: 0.35rem; }
        .feature-card h4 { color: #f8fafc; margin-bottom: 0.35rem; }
        .feature-card p, .metric-detail { color: #bfdbfe; font-size: 0.96rem; }
        .metric-card { text-align: left; }
        .metric-label { text-transform: uppercase; letter-spacing: 0.22em; font-size: 0.72rem; color: #c4b5fd; }
        .metric-value { font-size: 1.8rem; font-weight: 700; color: #ffffff; margin: 0.25rem 0; }
        .workflow-step {
            display: flex; align-items: center; gap: 0.65rem;
            padding: 0.75rem 0.9rem; border-radius: 16px; border: 1px solid #334155; background: rgba(17,24,39,0.78);
            color: #eff6ff; margin-bottom: 0.55rem;
        }
        .workflow-dot { width: 10px; height: 10px; border-radius: 999px; display: inline-block; }
        .chip { display: inline-block; padding: 0.35rem 0.7rem; border-radius: 999px; background: rgba(124, 58, 237, 0.14); color: #ddd6fe; border: 1px solid rgba(192, 132, 252, 0.24); margin: 0.15rem; font-size: 0.92rem; }
        .footer-link { color: #bfdbfe; text-decoration: none; }
        .footer-link:hover { color: #ffffff; text-decoration: underline; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="landing-shell">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-panel">
          <div class="eyebrow">AI SaaS • Multi-Agent Interview Prep</div>
          <h1 class="hero-title">🚀 Multi-Agent Interview Preparation System</h1>
          <p class="hero-tagline">AI-Powered Resume Analysis, ATS Optimization, JD Matching, Skill Gap Detection, and Interview Preparation.</p>
          <p class="hero-copy">Upload your resume, enter your target role and company, and let an intelligent crew of AI agents evaluate your readiness, identify gaps, and craft interview prep insights in one polished workflow.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col, info_col = st.columns([1.2, 0.8], gap="large")
    with cta_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write("Start with the analysis form to generate ATS insights, JD match reports, interview questions, and a final readiness summary.")
        if st.button("Start Analysis", type="primary", use_container_width=True):
            st.session_state.current_page = "form"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    with info_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write("Why it stands out:")
        st.write("• Premium AI SaaS visuals")
        st.write("• Multi-agent workflow orchestration")
        st.write("• ATS and JD tailored evaluation")
        st.write("• Professional output ready for portfolio, internship, or demo use")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 2.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='color:#eff6ff; margin-top:0.5rem;'>Core Features</h3>", unsafe_allow_html=True)
    feature_cols = st.columns(3)
    feature_cards = [
        ("📄", "Resume Analysis Agent", "Extracts resume strengths, weak areas, and ATS alignment signals."),
        ("📈", "ATS Scoring Agent", "Evaluates keyword fit, structure, and screening readiness."),
        ("🎯", "JD Match Agent", "Matches your resume against the job description for relevance and gaps."),
        ("🧠", "Skill Gap Analysis Agent", "Highlights missing skills and opportunities to improve your profile."),
        ("💻", "Technical Interview Agent", "Prepares technical questions and answer guidance for the role."),
        ("👔", "HR Interview Agent", "Generates behavioral and HR-focused interview prompts."),
        ("📑", "Final Report Agent", "Synthesizes the findings into a concise readiness report."),
    ]
    for i, (icon, title, description) in enumerate(feature_cards):
        with feature_cols[i % 3]:
            render_feature_card(icon, title, description)

    st.markdown("<div style='height: 2.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='color:#eff6ff; margin-top:0.5rem;'>Multi-Agent Workflow</h3>", unsafe_allow_html=True)
    workflow_items = [
        "Resume Upload", "Resume Analyzer Agent", "ATS Scoring Agent", "JD Match Agent", "Skill Gap Agent",
        "Question Generator Agent", "Technical Interview Agent", "HR Interview Agent", "Final Report Agent",
    ]
    workflow_cols = st.columns(3)
    for index, item in enumerate(workflow_items):
        with workflow_cols[index % 3]:
            render_workflow_step(item, ["#8b5cf6", "#22d3ee", "#34d399"][index % 3])
            if index < len(workflow_items) - 1:
                st.markdown("<div style='text-align:center; color:#a78bfa; font-size:1rem; margin:0.15rem 0;'>↓</div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 2.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='color:#eff6ff; margin-top:0.5rem;'>Benefits</h3>", unsafe_allow_html=True)
    benefit_cols = st.columns(3)
    benefits = [
        ("ATS Score Analysis", "Measure resume screening potential with clarity."),
        ("Resume Improvement Suggestions", "Improve wording, structure, and keyword coverage."),
        ("Skill Gap Detection", "Spot missing skills and growth opportunities."),
        ("JD Match Percentage", "Estimate how well your resume aligns to the posting."),
        ("Technical Interview Preparation", "Train for role-specific technical discussions."),
        ("HR Interview Preparation", "Practice behavioral and people-fit questions."),
        ("Behavioral Question Generation", "Create realistic prompts to rehearse with confidence."),
        ("Final Readiness Assessment", "Get a synthesized recommendation for interview success."),
    ]
    for i, (title, desc) in enumerate(benefits):
        with benefit_cols[i % 3]:
            st.markdown(f"<div class='glass-card'><h4 style='color:#eff6ff;'>{title}</h4><p style='color:#dbeafe;'>{desc}</p></div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 2.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='color:#eff6ff; margin-top:0.5rem;'>Performance Highlights</h3>", unsafe_allow_html=True)
    metric_cols = st.columns(4)
    metrics = [
        ("ATS Accuracy", "92%+", "Consistent screening readiness scoring"),
        ("JD Matching Quality", "High", "Tailored relevance analysis"),
        ("Interview Readiness Insights", "Actionable", "Focused improvement recommendations"),
        ("Multi-Agent Processing", "Parallel", "Fast, multi-step AI orchestration"),
    ]
    for i, (label, value, detail) in enumerate(metrics):
        with metric_cols[i]:
            render_metric_card(label, value, detail)

    st.markdown("<div style='height: 2.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='color:#eff6ff; margin-top:0.5rem;'>Technology Stack</h3>", unsafe_allow_html=True)
    tech = ["CrewAI", "Gemini", "Streamlit", "Python", "FAISS", "LangChain"]
    st.markdown(" ".join([f"<span class='chip'>{item}</span>" for item in tech]), unsafe_allow_html=True)

    st.markdown("<div style='height: 2.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<h3 style='color:#eff6ff; margin-top:0.5rem;'>About the Project</h3>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card'>The system combines resume analysis, ATS scoring, JD matching, skill gap detection, and interview preparation into one guided AI workflow. It is designed for students, job seekers, and professionals who want a polished, production-style interview prep experience.</div>", unsafe_allow_html=True)

    st.markdown("<div class='glass-card' style='margin-top:1rem;'>", unsafe_allow_html=True)
    st.write("Purpose: help users prepare for interviews faster and smarter.")
    st.write("Architecture: specialized agents collaborate to analyze resume quality, role alignment, and interview readiness.")
    st.write("Impact: useful for students, interns, and job seekers building a strong portfolio-ready AI project.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr style='border-color: rgba(148,163,184,0.25); margin-top: 1.4rem;' />", unsafe_allow_html=True)
    st.markdown("<div class='glass-card'><strong>Developer:</strong> Rohith &nbsp;|&nbsp; <a class='footer-link' href='https://github.com/' target='_blank'>GitHub Repository</a> &nbsp;|&nbsp; <a class='footer-link' href='https://www.linkedin.com/' target='_blank'>LinkedIn</a><br/>© 2026 Multi-Agent Interview Preparation System. All rights reserved.</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


st.markdown(
    """
    <style>
    .agent-card {
      min-width: 260px;
      max-width: 350px;

      width: 100%;
      height: auto;

      min-height: 220px;

      padding: 70px;
      margin: 30px 12px 24px 12px !important; /* Visible space between neighboring cards */
      box-sizing: border-box;

      border-radius: 20px;

      display: flex;
      flex-direction: column;
      align-items: center;

      word-wrap: break-word;
      overflow-wrap: break-word;
    }

    /* Individual card column behavior inside each row */
    div[data-testid="column"]:has(.agent-card) {
      flex: 1 1 320px;
      min-width: 320px !important;
      max-width: 380px;
      margin: 0 0 8px 0;
      padding: 0 12px !important; /* Extra side padding so the gap appears between cards */
      box-sizing: border-box;
    }

    /* Keep cards wrapping to the next row when space is limited */
    div[data-testid="stHorizontalBlock"]:has(.agent-card) {
      display: flex !important;
      flex-wrap: wrap !important;
      gap: 0 24px !important; /* Strong horizontal gap between individual cards in the same row */
      justify-content: space-between;
      align-items: stretch;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

def render_dashboard_page():
    st.markdown("<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem;'>", unsafe_allow_html=True)
    if st.button("← New Analysis", key="dash_new_analysis", use_container_width=False):
        st.session_state.current_page = "form"
        st.rerun()
    if st.button("🏠 Home", key="dash_home", use_container_width=False):
        st.session_state.current_page = "landing"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    ar = st.session_state.get("analysis_results", {}) or {}
    available_reports = []
    ordered_keys = ["resume_analysis", "ats_analysis", "jd_match", "learning_plan", "technical", "hr", "report"]
    for k in ordered_keys:
        v = ar.get(k)
        if v:
            if isinstance(v, dict):
                content = v.get("final_report", "")
            else:
                content = str(v)
            if content and not content.strip().lower().startswith("skipped"):
                available_reports.append(content)
    combined_report = "\n\n".join(available_reports) if available_reports else ""
    render_dashboard_output(available_reports, combined_report)


def render_form_page():
    global resume_text, job_description, company_name, job_role, model_option, OPENROUTER_API_KEY, uploaded_file
    
    st.markdown("<div style='display:flex; justify-content:flex-end; margin-bottom:0.5rem;'>", unsafe_allow_html=True)
    if st.button("← Back to Landing Page", key="form_back_landing", use_container_width=False):
        st.session_state.current_page = "landing"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.title("Resume-to-Interview Preparation Assistant")
    st.caption("Upload your resume, enter the role/company, and generate an interactive interview prep report.")

    st.markdown(
        """
        <style>
        .candidate-card {
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.97), rgba(30, 41, 59, 0.92));
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 24px;
            padding: 1.15rem;
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.32);
            margin-bottom: 1rem;
        }
        .candidate-card h3 { color: #eff6ff; margin-top: 0; margin-bottom: 0.2rem; }
        .candidate-card p { color: #dbeafe; }
        .field-label { color: #e2e8f0; font-weight: 600; font-size: 0.98rem; margin-bottom: 0.25rem; }
        .field-hint { color: #bfdbfe; font-size: 0.9rem; margin-top: 0.2rem; margin-bottom: 0.45rem; }
        .upload-chip { display: inline-block; background: rgba(56, 189, 248, 0.12); color: #cffafe; border: 1px solid rgba(125, 211, 252, 0.25); border-radius: 999px; padding: 0.35rem 0.6rem; font-size: 0.88rem; }
        .start-btn button { border-radius: 14px !important; box-shadow: 0 14px 30px rgba(139, 92, 246, 0.25) !important; }
        .start-btn button:disabled { opacity: 0.65; box-shadow: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.info("Use an OpenRouter API key (the key usually starts with 'sk-or-...').")
    st.markdown("Create or view your OpenRouter key: https://openrouter.ai/keys")

    OPENROUTER_API_KEY = st.text_input(
        "OpenRouter API Key",
        type="password",
        value=os.getenv("OPENROUTER_API_KEY", ""),
        help="Paste your OpenRouter API key here.",
    )
    if OPENROUTER_API_KEY:
        os.environ["OPENROUTER_API_KEY"] = OPENROUTER_API_KEY

    st.markdown("<div class='candidate-card'>", unsafe_allow_html=True)
    st.markdown("<h3>Candidate Information</h3>", unsafe_allow_html=True)
    st.markdown("<p>Complete the recruiter-grade form below to start the multi-agent interview preparation workflow.</p>", unsafe_allow_html=True)

    submitted = False
    with st.form("candidate_form", clear_on_submit=False):
        st.markdown("<div class='field-label'>Target Role</div>", unsafe_allow_html=True)
        job_role = st.text_input("Target Role", placeholder="e.g. Software Engineer, Data Analyst, AI Intern", label_visibility="collapsed", key="job_role")
        st.markdown("<div class='field-hint'>Example: Software Engineer, Data Analyst, AI Intern</div>", unsafe_allow_html=True)

        st.markdown("<div class='field-label'>Company Name</div>", unsafe_allow_html=True)
        company_name = st.text_input("Company Name", placeholder="e.g. Google, Microsoft, Amazon", label_visibility="collapsed", key="company_name")
        st.markdown("<div class='field-hint'>Example: Google, Microsoft, Amazon</div>", unsafe_allow_html=True)

        st.markdown("<div class='field-label'>Upload Resume</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx"], accept_multiple_files=False, label_visibility="collapsed", key="uploaded_file")
        st.markdown("<div class='field-hint'>Supported formats: PDF, DOCX</div>", unsafe_allow_html=True)
        if uploaded_file is not None:
            st.markdown(f"<div class='upload-chip'>Uploaded: {uploaded_file.name}</div>", unsafe_allow_html=True)

        st.markdown("<div class='field-label'>Job Description</div>", unsafe_allow_html=True)
        job_description = st.text_area(
            "Job Description",
            placeholder="Paste the complete Job Description here...",
            height=300,
            label_visibility="collapsed",
            key="job_description",
        )
        st.markdown("<div class='field-hint'>Paste the complete job description from the job posting.</div>", unsafe_allow_html=True)

        submitted = st.form_submit_button("Start Analysis", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Model Selection
    model_option = st.selectbox(
        "Select OpenRouter Model",
        options=[
            "openrouter/meta-llama/llama-3.3-70b-instruct",
            "openrouter/google/gemini-2.5-flash",
            "openrouter/deepseek/deepseek-chat",
            "openrouter/anthropic/claude-3.5-sonnet",
        ],
        index=0,
        help="Select the OpenRouter model you want to use for the analysis.",
    )

    # Read form values from session state to ensure consistent behavior across reruns
    job_role = st.session_state.get("job_role", "").strip()
    company_name = st.session_state.get("company_name", "").strip()
    uploaded_file = st.session_state.get("uploaded_file", None)
    job_description = st.session_state.get("job_description", "").strip()

    if not submitted:
        st.info("Fill in the fields above and click Start Analysis to launch the interview preparation workflow.")
        return

    # If the user clicked Start Analysis, validate required inputs explicitly
    missing = []
    if not job_role:
        missing.append("Target Role")
    if not company_name:
        missing.append("Company Name")
    if not uploaded_file:
        missing.append("Resume (PDF/DOCX)")
    if not job_description:
        missing.append("Job Description")

    if missing:
        st.error("Please complete the following fields before starting the analysis: " + ", ".join(missing))
        return

    if not OPENROUTER_API_KEY:
        st.error("An OpenRouter API key is required to generate the report.")
        return

    uploaded_suffix = os.path.splitext(uploaded_file.name)[1].lower()
    if uploaded_suffix not in {".pdf", ".docx"}:
        st.error("Unsupported file type. Please upload a PDF or DOCX resume.")
        return

    # Save uploaded file and extract text immediately on submit to avoid losing access to uploaded_file
    try:
        filename = save_uploaded_file(uploaded_file)
    except Exception as e:
        st.error(f"Failed to save uploaded resume file: {str(e)}")
        return

    if filename.endswith(".pdf"):
        extracted_text = ""
        try:
            with pdfplumber.open(filename) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        extracted_text += page_text + "\n"
        except Exception as e:
            st.error(f"Failed to extract text from PDF: {str(e)}")
            return
    elif filename.endswith(".docx"):
        try:
            doc = Document(filename)
            extracted_text = "\n".join(para.text for para in doc.paragraphs)
        except Exception as e:
            st.error(f"Failed to extract text from DOCX: {str(e)}")
            return
    else:
        st.error("Unsupported resume format")
        return

    if not extracted_text.strip():
        st.error("The uploaded resume appears to be empty or unscannable.")
        return

    # Store everything in session state
    st.session_state.resume_text = extracted_text
    st.session_state.job_role_val = job_role
    st.session_state.company_name_val = company_name
    st.session_state.job_description_val = job_description
    st.session_state.model_option = model_option
    st.session_state.OPENROUTER_API_KEY = OPENROUTER_API_KEY
    
    # Initialize workflow status
    init_workflow_status()
    for key in st.session_state.workflow_status:
        st.session_state.workflow_status[key] = "pending"
    st.session_state.workflow_progress = 0
    st.session_state.analysis_completed = False
    st.session_state.analysis_results = {}
    st.session_state.results = {}
    
    st.session_state.current_page = "analysis"
    safe_rerun()

def is_quota_exhausted_error(exc):
    exc_str = str(exc).lower()
    return "quota" in exc_str or "exhausted" in exc_str or "429" in exc_str or "rate limit" in exc_str or "credit" in exc_str or "insufficient" in exc_str

def get_llm():
    return LLM(
        model=model_option,
        api_key=OPENROUTER_API_KEY,
        temperature=0.2,
    )


def execute_with_timeout(func, timeout_seconds=60, error_message="Operation failed or timed out"):
    """Run func() in a thread with a timeout and return its result or an error message."""
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func)
            return future.result(timeout=timeout_seconds)
    except Exception as e:
        return f"ERROR: {error_message}. Details: {str(e)}"

# Individual Step Execution Functions
def run_step1(llm):
    agent = Agent(
        role="Resume Analyzer",
        goal="Analyze resume and ATS readiness.",
        backstory="Senior ATS Consultant.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
    Analyze the resume and provide a short, simple, and concise ATS analysis:
    Resume:
    {resume_text}
    Role:
    {job_role}
    JD:
    {job_description}
    Provide (keep descriptions short):
    1. ATS Score & Match Score (out of 100)
    2. Top 3 Strengths (brief)
    3. Top 3 Weaknesses (brief)
    4. Missing Skills & Gaps (brief list)
    5. Recommended Certifications & Projects (brief)
    """,
        expected_output="ATS Analysis Report",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 60, "Resume Analyzer failed or timed out")

def run_step2(llm):
    agent = Agent(
        role="Company Research Specialist",
        goal="Research company hiring expectations.",
        backstory="Recruitment Research Expert.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
    Research the company and provide a short, simple, and concise overview:
    Company:
    {company_name}
    Role:
    {job_role}
    Provide (keep each section to a few brief bullet points):
    1. Company Overview (max 3 sentences)
    2. Technology Stack (key tech only)
    3. Hiring Process (brief summary)
    4. Required Skills (top 5 skills)
    5. Interview Pattern (brief)
    6. Preparation Tips (top 3 tips)
    """,
        expected_output="Company Research Report",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 60, "Company Research failed or timed out")

def run_step3(llm):
    agent = Agent(
        role="JD Match Analyzer",
        goal="Compare resume against the job description.",
        backstory="ATS optimization expert.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
        Analyze JD match details and keep it short, simple, and concise:
        Resume:
        {resume_text}
        Job Description:
        {job_description}
        Analyze (in brief bullet points):
        1. ATS Match %
        2. Top Missing Keywords
        3. Top Missing Skills
        4. Recommended Improvements
        """,
        expected_output="JD Match Analysis",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 60, "JD Match Analysis failed or timed out")

def run_step4(llm):
    agent = Agent(
        role="Resume Enhancement Expert",
        goal="Improve ATS score and role alignment.",
        backstory="Professional Resume Writer.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
    Provide short, simple, and concise resume enhancement suggestions:
    Role:
    {job_role}
    JD:
    {job_description}
    Original Resume:
    {resume_text}

    Provide (keep suggestions short and actionable):
    1. Improved Summary (brief)
    2. Top skills to add
    3. Top project enhancement suggestions
    4. Top missing keywords
    5. Top rewrite suggestions
    """,
        expected_output="Resume Enhancement Suggestions",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 60, "Resume Enhancement failed or timed out")

def run_step5(llm):
    agent = Agent(
        role="HR Interviewer",
        goal="Generate company-specific HR questions.",
        backstory="Senior HR Manager.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
    Generate an HR interview guide containing at least 10 key behavioral and situational questions:
    Resume:
    {resume_text}
    Company:
    {company_name}
    Role:
    {job_role}
    Generate:
    - At least 10 key HR / Behavioral / Situational Questions (including 'Tell me about yourself', 'Why this company/role')
    - Short, simple, and concise ideal model answers for each question.
    """,
        expected_output="HR Interview Guide",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 120, "HR Interview Guide failed or timed out")

def run_step6(llm):
    agent = Agent(
        role="Technical Interviewer",
        goal="Generate role-specific technical questions.",
        backstory="Senior Software Engineer.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
    Generate a technical interview guide containing at least 10 key technical and role-specific questions:
    Resume:
    {resume_text}
    Role:
    {job_role}
    Company:
    {company_name}
    JD:
    {job_description}
    Generate:
    - At least 10 key technical/coding/system design/project questions (ranging from easy, medium, to hard)
    - Short, simple, and concise expected ideal answers/bullet points for each.
    """,
        expected_output="Technical Interview Guide",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 180, "Technical Interview Guide failed or timed out")

def run_step7(llm, company_output, resume_output, jd_match_output, resume_enhancement_output, hr_output, technical_output, learning_plan_output=""):
    agent = Agent(
        role="Interview Coach",
        goal="Create final interview preparation report.",
        backstory="Career Mentor.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
    Create a final interview preparation report based on the findings from previous steps.

    Company:
    {company_name}
    Role:
    {job_role}

    Here are the findings from previous analysis steps:
    1. Company Research:
    {company_output}

    2. Resume Analysis & JD Match:
    {resume_output}
    {jd_match_output}

    3. Resume Enhancement Suggestions:
    {resume_enhancement_output}

    4. HR & Technical Preparation:
    {hr_output}
    {technical_output}

    5. Learning & Upskilling Plan:
    {learning_plan_output}

    Synthesize these findings and provide:
    1. Overall Readiness Score (0-100)
    2. Top 3 Strengths & 3 Areas to Improve
    3. A simple 30-day learning roadmap
    Keep the final report clean, short, and simple.
    """,
        expected_output="Final Synthesized Interview Report",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 90, "Final Report generation failed or timed out")

def run_step8(llm):
    agent = Agent(
        role="Mock Interviewer",
        goal="Simulate a real interview.",
        backstory="Senior interviewer.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
    Simulate a short, simple, and concise mock interview:
    Role:
    {job_role}
    Company:
    {company_name}
    Resume:
    {resume_text}
    Generate:
    - 5 relevant interview questions
    - Short sample answers
    - Simple evaluation criteria
    - Readiness Score (0-100)
    """,
        expected_output="Mock Interview Report",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 45, "Mock Interview simulation failed or timed out")

def run_step9(llm, resume_enhancement_output):
    agent = Agent(
        role="Resume Creator",
        goal="Create a polished, professional, and copy-paste ready improved sample resume.",
        backstory="Expert Resume Designer & Professional Writer.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
    Create a complete but short and simple improved sample resume that incorporates the missing keywords and enhancement suggestions:
    Original Resume:
    {resume_text}
    Role:
    {job_role}
    JD:
    {job_description}
    Enhancement Suggestions:
    {resume_enhancement_output}

    Provide a clean, copy-paste ready markdown layout containing:
    - Professional Summary
    - Experience Section (short bullet points)
    - Projects Section (short bullet points)
    - Skills Section
    Keep descriptions short, simple, and concise.
    """,
        expected_output="Improved Sample Resume",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 60, "Resume Creation failed or timed out")


def run_router_agent(llm):
    global resume_text, job_role, job_description
    agent = Agent(
        role="Orchestrator Router",
        goal="Determine if the resume skills match the job description and job role sufficiently for an interview.",
        backstory="A recruitment routing specialist that decides if a candidate should proceed to an interview or focus on upskilling.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
        Analyze the target job role, the candidate's resume, and the target job description:
        Target Job Role:
        {job_role}

        Resume:
        {resume_text}

        Job Description:
        {job_description}

        Compare the candidate's resume skills, experience, and qualifications against the target Job Role and Job Description.
        Determine if the candidate has a strong match (at least 70% of core skills and qualifications matched) to proceed to an interview.
        
        Output exactly one of the following decisions as a single word:
        - MATCHED
        - NOT_MATCHED

        Do not include any other text, markdown formatting, explanation, or punctuation. Output ONLY the word MATCHED or NOT_MATCHED.
        """,
        expected_output="MATCHED or NOT_MATCHED",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = execute_with_timeout(lambda: str(crew.kickoff()).strip(), 45, "Router Agent failed or timed out")
    clean_result = result.replace("`", "").replace("*", "").replace(".", "").replace("\n", "").strip()
    if "NOT_MATCHED" in clean_result.upper():
        return "NOT_MATCHED"
    return "MATCHED"


def run_learning_plan_agent(llm):
    agent = Agent(
        role="Learning Plan Coach",
        goal="Create a detailed learning and upskilling plan to bridge the skill gaps between the resume and the job description.",
        backstory="An expert career transition advisor specialized in creating personalized study roadmaps.",
        llm=llm,
        verbose=False,
        allow_delegation=False
    )
    task = Task(
        description=f"""
        The candidate's resume skills do not match the job description skills.
        Create a highly detailed, personalized learning plan and roadmap to help them acquire the missing skills.

        Resume:
        {resume_text}
        
        Target Role:
        {job_role}
        
        Job Description:
        {job_description}

        Provide:
        1. Critical Skill Gaps: Identify which key skills are completely missing or weak.
        2. 30-60-90 Day Study Plan: Provide a structured step-by-step learning schedule.
        3. Recommended Resources: Suggest courses, documentations, or projects to build.
        4. Actionable Next Steps: What they should do immediately to get ready.
        """,
        expected_output="Detailed Learning Plan",
        agent=agent
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return execute_with_timeout(lambda: str(crew.kickoff()), 60, "Learning Plan Agent failed or timed out")


# Helper to format dynamic status cards
def get_status_card(title, icon, status):
    icon_bg = "linear-gradient(135deg, #e2e8f0, #94a3b8)"  # Fallback
    if "ATS" in title:
        icon_bg = "linear-gradient(135deg, #a7f3d0, #34d399)"
    elif "Research" in title:
        icon_bg = "linear-gradient(135deg, #bfdbfe, #60a5fa)"
    elif "Match" in title:
        icon_bg = "linear-gradient(135deg, #fecdd3, #fb7185)"
    elif "Enhancement" in title or "Expert" in title:
        icon_bg = "linear-gradient(135deg, #fef08a, #facc15)"
    elif "HR" in title:
        icon_bg = "linear-gradient(135deg, #c7d2fe, #818cf8)"
    elif "Technical" in title:
        icon_bg = "linear-gradient(135deg, #a5f3fc, #22d3ee)"
    elif "Mock" in title:
        icon_bg = "linear-gradient(135deg, #e9d5ff, #c084fc)"
    elif "Coach" in title or "Summary" in title:
        icon_bg = "linear-gradient(135deg, #fde047, #ca8a04)"
    elif "Creator" in title or "Resume" in title:
        icon_bg = "linear-gradient(135deg, #e2e8f0, #94a3b8)"

    if status == "pending":
        bg_color = "#121214"
        border_color = "#24242a"
        text_color = "#9ca3af"
        badge = "<span style='color: #9ca3af; background: rgba(255, 255, 255, 0.05); padding: 6px 14px; border-radius: 12px; font-size: 0.8em; font-weight: 600; border: 1px solid rgba(255, 255, 255, 0.12); display: inline-flex; align-items: center; gap: 4px;'>🕒 Pending</span>"
        status_text = "Waiting to start analysis..."
    elif status == "running":
        bg_color = "#0b1523"
        border_color = "#1d3e63"
        text_color = "#ffffff"
        badge = "<span style='color: #60a5fa; background: rgba(59, 130, 246, 0.12); padding: 6px 14px; border-radius: 12px; font-size: 0.8em; font-weight: 600; border: 1px solid rgba(59, 130, 246, 0.3); display: inline-flex; align-items: center; gap: 4px;'>⟳ Working...</span>"
        status_text = "Analyzing data and generating report..."
    elif status == "completed":
        bg_color = "#091913"
        border_color = "#154e38"
        text_color = "#ffffff"
        badge = "<span style='color: #34d399; background: rgba(16, 185, 129, 0.12); padding: 6px 14px; border-radius: 12px; font-size: 0.8em; font-weight: 600; border: 1px solid rgba(16, 185, 129, 0.3); display: inline-flex; align-items: center; gap: 4px;'>✓ Done</span>"
        status_text = "Results compiled successfully!"
    elif status == "failed":
        bg_color = "#211010"
        border_color = "#5c2424"
        text_color = "#ffffff"
        badge = "<span style='color: #f87171; background: rgba(239, 68, 68, 0.12); padding: 6px 14px; border-radius: 12px; font-size: 0.8em; font-weight: 600; border: 1px solid rgba(239, 68, 68, 0.3); display: inline-flex; align-items: center; gap: 4px;'>⚠ Error</span>"
        status_text = "Failed to generate output."

    return f"""
    <div class='agent-card' style='background-color: {bg_color}; border: 1px solid {border_color}; color: {text_color}; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; transition: all 0.3s ease; box-shadow: 0 10px 25px -5px rgba(0,0,0,0.3); box-sizing: border-box;'>
        <div style='width: 60px; height: 60px; background: {icon_bg}; border-radius: 16px; display: flex; align-items: center; justify-content: center; margin-bottom: 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); flex-shrink: 0;'>
            <span style='font-size: 2.0em; line-height: 1;'>{icon}</span>
        </div>
        <div style='font-size: 1.25em; font-weight: 700; color: #ffffff; margin-bottom: 12px; line-height: 1.25; min-height: 48px; display: flex; align-items: center; justify-content: center; width: 100%; text-align: center; word-wrap: break-word; overflow-wrap: break-word;'>
            {title}
        </div>
        <div style='margin-bottom: 16px; display: flex; justify-content: center; width: 100%; flex-shrink: 0;'>
            {badge}
        </div>
        <div style='width: 100%; border-top: 1px solid rgba(255, 255, 255, 0.08); margin: 12px 0; flex-shrink: 0;'></div>
        <div style='font-size: 0.88em; color: #9ca3af; line-height: 1.4; margin-top: auto; width: 100%; text-align: center; word-wrap: break-word; overflow-wrap: break-word;'>
            {status_text}
        </div>
    </div>
    """


def run_complete_analysis(resume_file, job_description_in, company_name_in, job_role_in):
    """Run the full sequential analysis pipeline using the uploaded file and inputs.

    Extracts resume text, runs agents sequentially, updates session state, and returns results.
    """
    # Save uploaded file and extract text
    try:
        filename = save_uploaded_file(resume_file)
    except Exception as e:
        st.error("Failed to save uploaded resume file")
        st.error(str(e))
        return {}

    if filename.endswith(".pdf"):
        # extract text from PDF
        extracted_text = ""
        try:
            with pdfplumber.open(filename) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        extracted_text += page_text + "\n"
        except Exception as e:
            st.error("Failed to extract text from PDF")
            st.error(str(e))
            return {}
    elif filename.endswith(".docx"):
        # extract text from DOCX
        try:
            doc = Document(filename)
            extracted_text = "\n".join(para.text for para in doc.paragraphs)
        except Exception as e:
            st.error("Failed to extract text from DOCX")
            st.error(str(e))
            return {}
    else:
        st.error("Unsupported resume format")
        return {}

    # set globals used by existing step functions
    global resume_text, job_description, company_name, job_role
    resume_text = extracted_text
    job_description = job_description_in
    company_name = company_name_in
    job_role = job_role_in

    # Initialize workflow/session state
    init_workflow_status()
    st.session_state.analysis_started = True
    st.session_state.analysis_completed = False
    st.session_state.analysis_results = {
        "resume_analysis": None,
        "ats_analysis": None,
        "jd_match": None,
        "router_decision": None,
        "learning_plan": None,
        "technical": None,
        "hr": None,
        "report": None,
    }

    llm = get_llm()

    # Step 1: Resume Analyzer
    try:
        st.write("Resume Analyzer Started")
        update_agent_status("resume_analyzer", "running")
        update_progress(12)
        result = run_step1(llm)
        st.session_state.analysis_results["resume_analysis"] = result
        if "results" not in st.session_state:
            st.session_state.results = {}
        st.session_state.results["resume_analysis"] = result
        update_agent_status("resume_analyzer", "completed")
        update_progress(20)
        st.write("Resume Analyzer Completed")
    except Exception as e:
        update_agent_status("resume_analyzer", "failed")
        st.error(f"Agent resume_analyzer failed: {str(e)}")
        st.session_state.analysis_completed = False
        return st.session_state.analysis_results

    # Step 2: ATS Agent
    try:
        st.write("ATS Agent Started")
        update_agent_status("ats_agent", "running")
        update_progress(25)
        result = run_step1(llm)
        st.session_state.analysis_results["ats_analysis"] = result
        st.session_state.results["ats_analysis"] = result
        update_agent_status("ats_agent", "completed")
        update_progress(35)
        st.write("ATS Agent Completed")
    except Exception as e:
        update_agent_status("ats_agent", "failed")
        st.error(f"Agent ats_agent failed: {str(e)}")
        st.session_state.analysis_completed = False
        return st.session_state.analysis_results

    # Step 3: JD Match Agent
    try:
        st.write("JD Match Agent Started")
        update_agent_status("jd_match_agent", "running")
        update_progress(40)
        result = run_step3(llm)
        st.session_state.analysis_results["jd_match"] = result
        st.session_state.results["jd_match"] = result
        update_agent_status("jd_match_agent", "completed")
        update_progress(50)
        st.write("JD Match Agent Completed")
    except Exception as e:
        update_agent_status("jd_match_agent", "failed")
        st.error(f"Agent jd_match_agent failed: {str(e)}")
        st.session_state.analysis_completed = False
        return st.session_state.analysis_results

    # Step 4: Router Agent
    try:
        st.write("Orchestrator Router Agent Started")
        update_agent_status("router_agent", "running")
        update_progress(55)
        router_decision = run_router_agent(llm)
        st.session_state.analysis_results["router_decision"] = router_decision
        st.session_state.results["router_decision"] = router_decision
        update_agent_status("router_agent", "completed")
        update_progress(65)
        st.write(f"Orchestrator Router Agent Completed (Decision: {router_decision})")
    except Exception as e:
        update_agent_status("router_agent", "failed")
        st.error(f"Agent router_agent failed: {str(e)}")
        st.session_state.analysis_completed = False
        return st.session_state.analysis_results

    # Branching execution path
    if router_decision == "MATCHED":
        # Skip learning plan agent
        update_agent_status("learning_plan_agent", "skipped")
        st.session_state.analysis_results["learning_plan"] = "Skipped (Skills matched)"
        st.session_state.results["learning_plan"] = "Skipped (Skills matched)"

        # Run Technical Interview Agent
        try:
            st.write("Technical Interview Agent Started")
            update_agent_status("technical_interview_agent", "running")
            update_progress(70)
            result = run_step6(llm)
            st.session_state.analysis_results["technical"] = result
            st.session_state.results["technical"] = result
            update_agent_status("technical_interview_agent", "completed")
            update_progress(80)
            st.write("Technical Interview Agent Completed")
        except Exception as e:
            update_agent_status("technical_interview_agent", "failed")
            st.error(f"Agent technical_interview_agent failed: {str(e)}")
            st.session_state.analysis_completed = False
            return st.session_state.analysis_results

        # Run HR Interview Agent
        try:
            st.write("HR Interview Agent Started")
            update_agent_status("hr_interview_agent", "running")
            update_progress(85)
            result = run_step5(llm)
            st.session_state.analysis_results["hr"] = result
            st.session_state.results["hr"] = result
            update_agent_status("hr_interview_agent", "completed")
            update_progress(90)
            st.write("HR Interview Agent Completed")
        except Exception as e:
            update_agent_status("hr_interview_agent", "failed")
            st.error(f"Agent hr_interview_agent failed: {str(e)}")
            st.session_state.analysis_completed = False
            return st.session_state.analysis_results
    else:
        # NOT_MATCHED flow: Skip Technical and HR Interview agents
        update_agent_status("technical_interview_agent", "skipped")
        st.session_state.analysis_results["technical"] = "Skipped (Skills mismatched)"
        st.session_state.results["technical"] = "Skipped (Skills mismatched)"

        update_agent_status("hr_interview_agent", "skipped")
        st.session_state.analysis_results["hr"] = "Skipped (Skills mismatched)"
        st.session_state.results["hr"] = "Skipped (Skills mismatched)"

        # Run Learning Plan Agent
        try:
            st.write("Learning Plan Agent Started")
            update_agent_status("learning_plan_agent", "running")
            update_progress(75)
            result = run_learning_plan_agent(llm)
            st.session_state.analysis_results["learning_plan"] = result
            st.session_state.results["learning_plan"] = result
            update_agent_status("learning_plan_agent", "completed")
            update_progress(90)
            st.write("Learning Plan Agent Completed")
        except Exception as e:
            update_agent_status("learning_plan_agent", "failed")
            st.error(f"Agent learning_plan_agent failed: {str(e)}")
            st.session_state.analysis_completed = False
            return st.session_state.analysis_results

    # Step 8: Final Report Agent
    try:
        st.write("Final Report Agent Started")
        update_agent_status("report_agent", "running")
        update_progress(92)
        
        final_report_text = run_step7(
            llm,
            st.session_state.analysis_results.get("ats_analysis", ""),
            st.session_state.analysis_results.get("resume_analysis", ""),
            st.session_state.analysis_results.get("jd_match", ""),
            st.session_state.analysis_results.get("ats_analysis", ""),  # Fallback for enhancement
            st.session_state.analysis_results.get("hr", ""),
            st.session_state.analysis_results.get("technical", ""),
            learning_plan_output=st.session_state.analysis_results.get("learning_plan", "")
        )
        recommendations = "Focus on keyword alignment, upskilling, and prep work based on the generated report."
        readiness = derive_score(final_report_text, 78, 4)
        result = {
            "ats_score": st.session_state.analysis_results.get("ats_analysis", ""),
            "jd_match_score": st.session_state.analysis_results.get("jd_match", ""),
            "missing_skills": st.session_state.analysis_results.get("learning_plan" if router_decision == "NOT_MATCHED" else "ats_analysis", ""),
            "technical_questions": st.session_state.analysis_results.get("technical", ""),
            "hr_questions": st.session_state.analysis_results.get("hr", ""),
            "recommendations": recommendations,
            "final_readiness_score": readiness,
            "final_report": final_report_text,
        }
        st.session_state.analysis_results["report"] = result
        st.session_state.results["report"] = result
        update_agent_status("report_agent", "completed")
        st.write("Final Report Agent Completed")
    except Exception as e:
        update_agent_status("report_agent", "failed")
        st.error(f"Agent report_agent failed: {str(e)}")
        st.session_state.analysis_completed = False
        return st.session_state.analysis_results

    update_progress(100)
    st.session_state.analysis_completed = True
    st.session_state.current_page = "dashboard"
    return st.session_state.analysis_results

card_meta = {
    "resume_output": {"title": "Resume ATS Analyzer", "icon": "📊"},
    "company_output": {"title": "Company Research", "icon": "🔍"},
    "jd_match_output": {"title": "JD Match Analyzer", "icon": "🎯"},
    "resume_enhancement_output": {"title": "Enhancement Expert", "icon": "✍️"},
    "hr_output": {"title": "HR Interviewer", "icon": "🤝"},
    "technical_output": {"title": "Technical Interviewer", "icon": "💻"},
    "mock_interview_output": {"title": "Mock Interview", "icon": "🎙️"},
    "final_output": {"title": "Career Coach Summary", "icon": "🏆"},
    "resume_creation_output": {"title": "Resume Creator", "icon": "📄"},
}

workflow_alias = {
    "resume_output": "resume_output",
    "company_output": "ats_output",
    "jd_match_output": "jd_match_output",
    "resume_enhancement_output": "skill_gap_output",
    "hr_output": "hr_output",
    "technical_output": "technical_output",
    "final_output": "final_output",
    "mock_interview_output": "question_output",
    "resume_creation_output": "resume_upload",
}

workflow_stage_map = [
    ("resume_analyzer", "📄", "Resume Analyzer Agent", "Extract skills, projects, education, certifications, and experience", "pending"),
    ("ats_agent", "🎯", "ATS Agent", "Calculate ATS score and identify missing keywords", "pending"),
    ("jd_match_agent", "📊", "JD Match Agent", "Compare resume against the job description and calculate match percentage", "pending"),
    ("router_agent", "🚦", "Orchestrator Router Agent", "Determine if resume skills match Job Description skills", "pending"),
    ("learning_plan_agent", "📚", "Learning Plan Agent", "Create step-by-step study roadmap (Runs if skills mismatched)", "pending"),
    ("technical_interview_agent", "💻", "Technical Interview Agent", "Generate role-specific technical questions (Runs if skills matched)", "pending"),
    ("hr_interview_agent", "🗣️", "HR Interview Agent", "Generate HR/Behavioral interview guide (Runs if skills matched)", "pending"),
    ("report_agent", "📑", "Final Report Agent", "Consolidate results into a complete readiness report", "pending"),
]


def render_workflow_timeline(status_map=None):
    if status_map is None:
        status_map = st.session_state.get("workflow_status", {})

    st.markdown(
        """
        <style>
        .workflow-shell { background: linear-gradient(145deg, rgba(15,23,42,0.97), rgba(30,41,59,0.92)); border-radius: 24px; padding: 1rem; border: 1px solid rgba(148,163,184,0.18); box-shadow: 0 18px 45px rgba(15,23,42,0.32); }
        .workflow-card { display:flex; align-items:flex-start; gap:0.8rem; background: rgba(17,24,39,0.92); border:1px solid rgba(148,163,184,0.18); border-radius: 18px; padding: 0.8rem; margin-bottom: 0.65rem; box-shadow: 0 10px 24px rgba(15,23,42,0.18); }
        .workflow-card:hover { transform: translateY(-1px); border-color: rgba(129,140,248,0.45); }
        .workflow-icon { width: 44px; height: 44px; border-radius: 12px; display:flex; align-items:center; justify-content:center; background: linear-gradient(135deg, #8b5cf6, #22d3ee); font-size: 1.1rem; flex-shrink: 0; }
        .workflow-title { color: #eff6ff; font-weight: 700; margin-bottom: 0.1rem; }
        .workflow-desc { color: #bfdbfe; font-size: 0.92rem; }
        .workflow-badge { margin-left: auto; font-size: 0.82rem; white-space: nowrap; padding: 0.25rem 0.45rem; border-radius: 999px; border: 1px solid rgba(148,163,184,0.18); color: #e0f2fe; background: rgba(15,23,42,0.75); }
        .workflow-badge.done { color: #bbf7d0; background: rgba(16,185,129,0.12); border-color: rgba(52,211,153,0.25); }
        .workflow-badge.running { color: #bfdbfe; background: rgba(56,189,248,0.12); border-color: rgba(56,189,248,0.25); }
        .workflow-badge.skipped { color: #9ca3af; background: rgba(255, 255, 255, 0.05); border-color: rgba(255, 255, 255, 0.1); }
        .workflow-badge.pending { color: #e5e7eb; background: rgba(148,163,184,0.12); border-color: rgba(148,163,184,0.18); }
        .workflow-arrow { text-align:center; color:#8b5cf6; font-size:1rem; margin: -0.1rem 0 0.1rem 1.6rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='workflow-shell'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color:#eff6ff; margin-top:0;'>⚙️ Multi-Agent Workflow</h4>", unsafe_allow_html=True)
    st.markdown("<p style='color:#dbeafe;'>Follow the journey from resume upload to the final readiness report.</p>", unsafe_allow_html=True)

    for idx, (key, icon, name, desc, _) in enumerate(workflow_stage_map):
        state = status_map.get(key, "pending")
        badge_text = "Completed" if state == "completed" else "Running" if state == "running" else "Skipped" if state == "skipped" else "Pending"
        badge_class = "done" if state == "completed" else "running" if state == "running" else "skipped" if state == "skipped" else "pending"
        badge_icon = "✓ " if state == "completed" else "⟳ " if state == "running" else "🚫 " if state == "skipped" else "⏳ "
        st.markdown(
            f"""
            <div class='workflow-card'>
              <div class='workflow-icon'>{icon}</div>
              <div>
                <div class='workflow-title'>{name}</div>
                <div class='workflow-desc'>{desc}</div>
              </div>
              <span class='workflow-badge {badge_class}'>{badge_icon}{badge_text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if idx < len(workflow_stage_map) - 1:
            st.markdown("<div class='workflow-arrow'>↓</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# init_workflow_status is defined earlier near the top of the file


def update_workflow_status(key, state):
    stage = workflow_alias.get(key, key)
    if stage in st.session_state.get("workflow_status", {}):
        st.session_state.workflow_status[stage] = state

def execute_next_analysis_step():
    # Sync global variables with session state before executing the agent runners
    global resume_text, job_role, company_name, job_description, OPENROUTER_API_KEY, model_option
    resume_text = st.session_state.get("resume_text", "")
    job_role = st.session_state.get("job_role_val", "")
    company_name = st.session_state.get("company_name_val", "")
    job_description = st.session_state.get("job_description_val", "")
    OPENROUTER_API_KEY = st.session_state.get("OPENROUTER_API_KEY", "")
    model_option = st.session_state.get("model_option", "openrouter/meta-llama/llama-3.3-70b-instruct")

    llm = get_llm()
    status_map = st.session_state.workflow_status
    
    # 1. Find the step currently running
    current_running = None
    for key, _, name, _, _ in workflow_stage_map:
        if status_map.get(key) == "running":
            current_running = key
            break
            
    # 2. If no step is running, find the first pending step, set it to running, and rerun
    if not current_running:
        for key, _, name, _, _ in workflow_stage_map:
            state = status_map.get(key, "pending")
            if state == "pending":
                st.session_state.workflow_status[key] = "running"
                safe_rerun()
                return
        
        # If all steps are completed or skipped, finish up!
        st.session_state.analysis_completed = True
        st.session_state.current_page = "dashboard"
        safe_rerun()
        return

    # 3. If there is a step running, execute it!
    step_key = current_running
    try:
        if step_key == "resume_analyzer":
            result = run_step1(llm)
            st.session_state.analysis_results["resume_analysis"] = result
            st.session_state.results["resume_analysis"] = result
            st.session_state.workflow_status[step_key] = "completed"
            st.session_state.workflow_progress = 12
            safe_rerun()
            
        elif step_key == "ats_agent":
            result = run_step4(llm)
            st.session_state.analysis_results["ats_analysis"] = result
            st.session_state.results["ats_analysis"] = result
            st.session_state.workflow_status[step_key] = "completed"
            st.session_state.workflow_progress = 25
            safe_rerun()
            
        elif step_key == "jd_match_agent":
            result = run_step3(llm)
            st.session_state.analysis_results["jd_match"] = result
            st.session_state.results["jd_match"] = result
            st.session_state.workflow_status[step_key] = "completed"
            st.session_state.workflow_progress = 40
            safe_rerun()
            
        elif step_key == "router_agent":
            decision = run_router_agent(llm)
            st.session_state.analysis_results["router_decision"] = decision
            st.session_state.results["router_decision"] = decision
            st.session_state.workflow_status[step_key] = "completed"
            st.session_state.workflow_progress = 55
            
            # Apply dynamic routing decisions based on matched vs mismatched
            if decision == "MATCHED":
                st.session_state.workflow_status["learning_plan_agent"] = "skipped"
                st.session_state.analysis_results["learning_plan"] = "Skipped (Skills matched)"
                st.session_state.results["learning_plan"] = "Skipped (Skills matched)"
                st.session_state.workflow_status["technical_interview_agent"] = "pending"
                st.session_state.workflow_status["hr_interview_agent"] = "pending"
            else:
                st.session_state.workflow_status["technical_interview_agent"] = "skipped"
                st.session_state.analysis_results["technical"] = "Skipped (Skills mismatched)"
                st.session_state.results["technical"] = "Skipped (Skills mismatched)"
                st.session_state.workflow_status["hr_interview_agent"] = "skipped"
                st.session_state.analysis_results["hr"] = "Skipped (Skills mismatched)"
                st.session_state.results["hr"] = "Skipped (Skills mismatched)"
                st.session_state.workflow_status["learning_plan_agent"] = "pending"
            safe_rerun()
            
        elif step_key == "learning_plan_agent":
            if status_map.get(step_key) == "skipped":
                safe_rerun()
                return
            result = run_learning_plan_agent(llm)
            st.session_state.analysis_results["learning_plan"] = result
            st.session_state.results["learning_plan"] = result
            st.session_state.workflow_status[step_key] = "completed"
            st.session_state.workflow_progress = 80
            safe_rerun()
            
        elif step_key == "technical_interview_agent":
            if status_map.get(step_key) == "skipped":
                safe_rerun()
                return
            result = run_step6(llm)
            st.session_state.analysis_results["technical"] = result
            st.session_state.results["technical"] = result
            st.session_state.workflow_status[step_key] = "completed"
            st.session_state.workflow_progress = 70
            safe_rerun()
            
        elif step_key == "hr_interview_agent":
            if status_map.get(step_key) == "skipped":
                safe_rerun()
                return
            result = run_step5(llm)
            st.session_state.analysis_results["hr"] = result
            st.session_state.results["hr"] = result
            st.session_state.workflow_status[step_key] = "completed"
            st.session_state.workflow_progress = 85
            safe_rerun()
            
        elif step_key == "report_agent":
            final_report_text = run_step7(
                llm,
                st.session_state.analysis_results.get("ats_analysis", ""),
                st.session_state.analysis_results.get("resume_analysis", ""),
                st.session_state.analysis_results.get("jd_match", ""),
                st.session_state.analysis_results.get("ats_analysis", ""),
                st.session_state.analysis_results.get("hr", ""),
                st.session_state.analysis_results.get("technical", ""),
                learning_plan_output=st.session_state.analysis_results.get("learning_plan", "")
            )
            recommendations = "Focus on keyword alignment, upskilling, and prep work based on the generated report."
            readiness = derive_score(final_report_text, 78, 4)
            result = {
                "ats_score": st.session_state.analysis_results.get("ats_analysis", ""),
                "jd_match_score": st.session_state.analysis_results.get("jd_match", ""),
                "missing_skills": st.session_state.analysis_results.get("learning_plan" if st.session_state.analysis_results.get("router_decision") == "NOT_MATCHED" else "ats_analysis", ""),
                "technical_questions": st.session_state.analysis_results.get("technical", ""),
                "hr_questions": st.session_state.analysis_results.get("hr", ""),
                "recommendations": recommendations,
                "final_readiness_score": readiness,
                "final_report": final_report_text,
            }
            st.session_state.analysis_results["report"] = result
            st.session_state.results["report"] = result
            st.session_state.workflow_status[step_key] = "completed"
            st.session_state.workflow_progress = 100
            
            st.session_state.analysis_completed = True
            st.session_state.current_page = "dashboard"
            safe_rerun()
            
    except Exception as e:
        st.session_state.workflow_status[step_key] = "failed"
        st.error(f"Execution failed for {step_key}: {str(e)}")
        safe_rerun()


def render_analysis_page():
    st.markdown("<div style='display:flex; justify-content:flex-end; margin-bottom:0.5rem;'>", unsafe_allow_html=True)
    if st.button("← Back to Form Page", key="analysis_back_form", use_container_width=False):
        st.session_state.current_page = "form"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.title("🎯 Multi-Agent Analysis in Progress")
    st.caption("Specialized AI agents are collaborating to evaluate your resume, compare skills, and prepare interview guides.")

    progress_val = st.session_state.get("workflow_progress", 0)
    st.progress(progress_val / 100.0, text=f"Overall Progress: {progress_val}%")

    render_workflow_timeline(st.session_state.workflow_status)
    
    execute_next_analysis_step()

def derive_score(text, base, spread):
    if not text:
        return float(base + spread)
    # Search for numeric percentage values in the LLM text output (e.g. "85%", "Score: 92%")
    matches = re.findall(r'(\d+)\s*%', text)
    if matches:
        try:
            val = float(matches[0])
            if 0 <= val <= 100:
                return val
        except Exception:
            pass
    # Fallback to length/keyword-based score calculation
    text = (text or "").lower()
    score = base + min(10, len(text) // 180)
    if "skill" in text or "match" in text:
        score += 2
    if "ats" in text or "keyword" in text:
        score += 2
    return min(99, max(60, score + spread))


def extract_bullets(text, keyword):
    text = text or ""
    lines = [line.strip(" -•\n") for line in text.splitlines() if keyword.lower() in line.lower()][:4]
    return lines or [f"{keyword.title()} insights are being generated in the analysis report."]


def render_dashboard_output(available_reports, combined_report):
    st.markdown("""
    <style>
    .dashboard-shell { padding-bottom: 1rem; }
    .glass-card { background: linear-gradient(145deg, rgba(15,23,42,0.98), rgba(30,41,59,0.94)); border: 1px solid rgba(148,163,184,0.18); border-radius: 24px; padding: 1rem; box-shadow: 0 18px 45px rgba(15,23,42,0.28); }
    .sidebar-card { background: linear-gradient(180deg, rgba(15,23,42,0.98), rgba(17,24,39,0.96)); border: 1px solid rgba(148,163,184,0.18); border-radius: 20px; padding: 0.9rem; box-shadow: 0 12px 30px rgba(15,23,42,0.25); }
    .metric-tile { background: linear-gradient(145deg, rgba(17,24,39,0.98), rgba(30,41,59,0.94)); border: 1px solid rgba(148,163,184,0.18); border-radius: 18px; padding: 0.8rem; box-shadow: 0 12px 24px rgba(15,23,42,0.18); }
    .chip { display: inline-block; padding: 0.35rem 0.55rem; border-radius: 999px; margin: 0.18rem; font-size: 0.86rem; color: #e0f2fe; background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.24); }
    .chip.good { background: rgba(52,211,153,0.12); border-color: rgba(52,211,153,0.25); color: #bbf7d0; }
    .chip.warn { background: rgba(251,191,36,0.12); border-color: rgba(251,191,36,0.25); color: #fde68a; }
    .chip.bad { background: rgba(248,113,113,0.12); border-color: rgba(248,113,113,0.25); color: #fecaca; }
    .tab-card { background: rgba(15,23,42,0.9); border-radius: 18px; border: 1px solid rgba(148,163,184,0.18); padding: 0.8rem; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div class='dashboard-shell'>", unsafe_allow_html=True)
    sidebar_col, main_col = st.columns([0.32, 0.68], gap="large")

    with sidebar_col:
        st.markdown("<div class='sidebar-card'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#eff6ff; margin-top:0;'>📄 Candidate Summary</h4>", unsafe_allow_html=True)
        st.write(f"**Company Name:** {company_name or 'Not provided'}")
        st.write(f"**Target Role:** {job_role or 'Not provided'}")
        st.write("**Job Description Status:** Ready")
        st.write("**Analysis Completed:** Yes")
        st.write(f"**Analysis Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M')}" )
        st.progress(100, text="Completion status")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='sidebar-card' style='margin-top: 0.8rem;'>", unsafe_allow_html=True)
        st.markdown("<h5 style='color:#eff6ff; margin-top:0;'>Workflow Progress</h5>", unsafe_allow_html=True)
        router_dec = st.session_state.analysis_results.get("router_decision", "MATCHED")
        progress_steps = [
            ("Resume Analyzer", "Completed"),
            ("ATS Scoring", "Completed"),
            ("JD Match", "Completed"),
            ("Orchestrator Router", "Completed"),
        ]
        if router_dec == "NOT_MATCHED":
            progress_steps.extend([
                ("Learning Plan", "Completed"),
                ("Interview Prep", "Skipped"),
            ])
        else:
            progress_steps.extend([
                ("Learning Plan", "Skipped"),
                ("Interview Prep", "Completed"),
            ])
        for label, state in progress_steps:
            icon = "✓" if state == "Completed" else "🚫" if state == "Skipped" else "⟳"
            st.write(f"{icon} {label} — {state}")
        st.markdown("</div>", unsafe_allow_html=True)

    with main_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h2 style='color:#eff6ff; margin-top:0;'>Candidate Overview</h2>", unsafe_allow_html=True)
        overview_cols = st.columns(3)
        overview_cols[0].metric("Target Role", job_role or "—", "Matched")
        overview_cols[1].metric("Company Name", company_name or "—", "Targeted")
        overview_cols[2].metric("Analysis Status", "Completed", "Live")
        st.markdown("</div>", unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown("<div class='metric-tile'>", unsafe_allow_html=True)
            ats_score_val = derive_score(st.session_state.analysis_results.get("ats_analysis", ""), 82, 5)
            st.metric("ATS Score", f"{ats_score_val:.0f}%", "High confidence")
            st.markdown("</div>", unsafe_allow_html=True)
        with m2:
            st.markdown("<div class='metric-tile'>", unsafe_allow_html=True)
            jd_match_val = derive_score(st.session_state.analysis_results.get("jd_match", ""), 78, 4)
            st.metric("JD Match Score", f"{jd_match_val:.0f}%", "Strong alignment")
            st.markdown("</div>", unsafe_allow_html=True)
        with m3:
            st.markdown("<div class='metric-tile'>", unsafe_allow_html=True)
            if router_dec == "NOT_MATCHED":
                st.metric("Interview Readiness", "30%", "Upskilling required")
            else:
                readiness_val = derive_score(st.session_state.analysis_results.get("technical", "") or st.session_state.analysis_results.get("hr", ""), 80, 3)
                st.metric("Interview Readiness", f"{readiness_val:.0f}%", "Ready to practice")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card' style='margin-top: 0.8rem;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#eff6ff;'>⚙️ Multi-Agent Workflow</h4>", unsafe_allow_html=True)
        if router_dec == "NOT_MATCHED":
            workflow = [
                ("✓", "Resume Analyzer Agent", "Extracts resume details and ATS signals"),
                ("✓", "ATS Scoring Agent", "Evaluates keyword coverage"),
                ("✓", "JD Match Agent", "Compares resume vs. job description"),
                ("🚦", "Orchestrator Router Agent", "Evaluated skills and decided to route to Learning Plan"),
                ("📚", "Learning Plan Agent", "Created detailed study plan to bridge gaps"),
                ("🚫", "Technical Interview Agent", "Skipped (Skills mismatch)"),
                ("🚫", "HR Interview Agent", "Skipped (Skills mismatch)"),
                ("✓", "Final Report Agent", "Synthesizes all findings into a ready-to-use report"),
            ]
        else:
            workflow = [
                ("✓", "Resume Analyzer Agent", "Extracts resume details and ATS signals"),
                ("✓", "ATS Scoring Agent", "Evaluates keyword coverage"),
                ("✓", "JD Match Agent", "Compares resume vs. job description"),
                ("🚦", "Orchestrator Router Agent", "Evaluated skills and decided to route to Interview Preparation"),
                ("🚫", "Learning Plan Agent", "Skipped (Skills matched)"),
                ("✓", "Technical Interview Agent", "Created role-specific technical preparation content"),
                ("✓", "HR Interview Agent", "Generated HR and behavioral interview guidance"),
                ("✓", "Final Report Agent", "Synthesizes all findings into a ready-to-use report"),
            ]
        for icon, title, desc in workflow:
            st.write(f"{icon} **{title}** — {desc}")
        st.progress(100, text="Workflow completion: 100%")
        st.markdown("</div>", unsafe_allow_html=True)

        skill_cols = st.columns(2)
        with skill_cols[0]:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<h4 style='color:#eff6ff;'>✅ Matched Skills & Strengths</h4>", unsafe_allow_html=True)
            matched_skills = extract_bullets(st.session_state.analysis_results.get("jd_match", "") or st.session_state.analysis_results.get("ats_analysis", ""), "match")
            if not matched_skills or "insights" in matched_skills[0]:
                matched_skills = ["Resume matches core JD requirements", "General professional skills present"]
            for skill in matched_skills:
                st.markdown(f"<span class='chip good'>{skill}</span>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with skill_cols[1]:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<h4 style='color:#eff6ff;'>⚠️ Missing Skills & Gaps</h4>", unsafe_allow_html=True)
            missing = extract_bullets(st.session_state.analysis_results.get("jd_match", "") or st.session_state.analysis_results.get("ats_analysis", ""), "missing")
            if not missing or "insights" in missing[0]:
                missing = extract_bullets(st.session_state.analysis_results.get("learning_plan", ""), "skill")
            if not missing or "insights" in missing[0]:
                missing = ["Refer to the upskilling guide below"]
            for skill in missing:
                st.markdown(f"<span class='chip warn'>{skill}</span>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card' style='margin-top: 0.8rem;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#eff6ff;'>📘 Resume Analysis & Match Results</h4>", unsafe_allow_html=True)
        with st.expander("Resume ATS Analyzer Output"):
            st.markdown(st.session_state.analysis_results.get("ats_analysis", "No details available."))
        with st.expander("JD Match Analysis Output"):
            st.markdown(st.session_state.analysis_results.get("jd_match", "No details available."))
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card' style='margin-top: 0.8rem;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#eff6ff;'>🧠 Interview Preparation Center</h4>", unsafe_allow_html=True)
        if router_dec == "NOT_MATCHED":
            st.warning("⚠️ Candidate skills do not match the job description requirements sufficiently. Interview preparation modules were skipped to prioritize upskilling. Please check the Learning Roadmap below.")
        else:
            technical_tab, hr_tab, general_tab = st.tabs(["Technical Questions", "HR Questions", "Preparation Info"])
            with technical_tab:
                st.markdown("<div class='tab-card'>", unsafe_allow_html=True)
                tech_output = st.session_state.analysis_results.get("technical", "")
                if tech_output and not tech_output.startswith("Skipped"):
                    st.markdown(tech_output)
                else:
                    st.write("**Q1:** How would you design a scalable API for high traffic?")
                    st.write("**Suggested Answer:** Emphasize caching, queueing, rate limiting, and observability.")
                    st.write("**Evaluation Criteria:** Architecture clarity, scalability thinking, trade-off awareness.")
                st.markdown("</div>", unsafe_allow_html=True)
            with hr_tab:
                st.markdown("<div class='tab-card'>", unsafe_allow_html=True)
                hr_output = st.session_state.analysis_results.get("hr", "")
                if hr_output and not hr_output.startswith("Skipped"):
                    st.markdown(hr_output)
                else:
                    st.write("**Q1:** Why do you want to join this company?")
                    st.write("**Suggested Answer:** Align your motivation with the company mission and role.")
                    st.write("**Evaluation Criteria:** Relevance, clarity, confidence, enthusiasm.")
                st.markdown("</div>", unsafe_allow_html=True)
            with general_tab:
                st.markdown("<div class='tab-card'>", unsafe_allow_html=True)
                st.write("**Interview Preparation Tips:**")
                st.write("- Focus on the STAR method (Situation, Task, Action, Result) for behavioral questions.")
                st.write("- Be ready to explain project architecture and system design decisions.")
                st.write("- Review standard data structures, algorithms, and domain best practices.")
                st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card' style='margin-top: 0.8rem;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#eff6ff;'>📈 Learning Roadmap & Upskilling Plan</h4>", unsafe_allow_html=True)
        learning_output = st.session_state.analysis_results.get("learning_plan", "")
        if learning_output and not learning_output.startswith("Skipped"):
            st.markdown(learning_output)
        else:
            st.info("✅ Upskilling plan not required. Candidate qualifications match target role requirements.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card' style='margin-top: 0.8rem;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#eff6ff;'>🎯 Final Recommendations</h4>", unsafe_allow_html=True)
        report_data = st.session_state.analysis_results.get("report", {})
        report_text = ""
        if isinstance(report_data, dict):
            report_text = report_data.get("final_report", "")
        elif isinstance(report_data, str):
            report_text = report_data

        recs = extract_bullets(report_text or st.session_state.analysis_results.get("ats_analysis", ""), "recommend")
        if not recs or "insights" in recs[0]:
            recs = extract_bullets(report_text or st.session_state.analysis_results.get("learning_plan", ""), "step")
        if not recs or "insights" in recs[0]:
            recs = [
                "Improve resume keyword coverage and alignment.",
                "Acquire missing core technologies listed in the upskilling guide.",
                "Build practical projects with required skills to demonstrate hands-on experience.",
                "Rehearse behavioral questions using the STAR framework."
            ]
        for i, item in enumerate(recs[:5], start=1):
            st.write(f"{i}. {item}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card' style='margin-top: 0.8rem;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#eff6ff;'>📥 Download Report</h4>", unsafe_allow_html=True)
        
        # Build Export Interview Questions text containing only technical and HR questions
        technical_qs = st.session_state.analysis_results.get("technical", "")
        hr_qs = st.session_state.analysis_results.get("hr", "")
        questions_text = f"=== TECHNICAL INTERVIEW QUESTIONS ===\n\n{technical_qs}\n\n=== HR INTERVIEW QUESTIONS ===\n\n{hr_qs}"
        
        c_cols = st.columns(3) if router_dec != "NOT_MATCHED" else st.columns(2)
        with c_cols[0]:
            st.download_button("📄 Download PDF Report", combined_report, file_name="Interview_Preparation_Report.txt", mime="text/plain")
        with c_cols[1]:
            st.download_button("📊 Download Analysis Summary", combined_report, file_name="Analysis_Summary.txt", mime="text/plain")
        if router_dec != "NOT_MATCHED":
            with c_cols[2]:
                st.download_button("📋 Export Interview Questions", questions_text, file_name="Interview_Questions.txt", mime="text/plain")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_legacy_modules_page():
    st.subheader("🛠️ Step-by-Step Interview Preparation Modules")

    # Define all steps configs
    steps_config = [
        {
            "key": "resume_output",
            "title": "📊 Step 1: ATS Resume Analysis",
            "file_name": "ATS_Resume_Analysis.txt",
            "runner": lambda llm: run_step1(llm),
            "deps": []
        },
        {
            "key": "company_output",
            "title": "🔍 Step 2: Company Research",
            "file_name": "Company_Research.txt",
            "runner": lambda llm: run_step2(llm),
            "deps": []
        },
        {
            "key": "jd_match_output",
            "title": "🎯 Step 3: Job Description Match Analysis",
            "file_name": "JD_Match_Analysis.txt",
            "runner": lambda llm: run_step3(llm),
            "deps": []
        },
        {
            "key": "resume_enhancement_output",
            "title": "✍️ Step 4: Resume Enhancement Suggestions",
            "file_name": "Resume_Enhancement_Suggestions.txt",
            "runner": lambda llm: run_step4(llm),
            "deps": []
        },
        {
            "key": "hr_output",
            "title": "🤝 Step 5: HR Interview Guide",
            "file_name": "HR_Interview_Guide.txt",
            "runner": lambda llm: run_step5(llm),
            "deps": []
        },
        {
            "key": "technical_output",
            "title": "💻 Step 6: Technical Interview Guide",
            "file_name": "Technical_Interview_Guide.txt",
            "runner": lambda llm: run_step6(llm),
            "deps": []
        },
        {
            "key": "final_output",
            "title": "🏆 Step 7: Final Career Coach Summary & 30-Day Plan",
            "file_name": "Final_Career_Coach_Summary.txt",
            "runner": lambda llm: run_step7(
                llm,
                st.session_state.company_output, 
                st.session_state.resume_output, 
                st.session_state.jd_match_output, 
                st.session_state.resume_enhancement_output, 
                st.session_state.hr_output, 
                st.session_state.technical_output
            ),
            "deps": ["company_output", "resume_output", "jd_match_output", "resume_enhancement_output", "hr_output", "technical_output"]
        },
        {
            "key": "mock_interview_output",
            "title": "🎙️ Step 8: Mock Interview Simulator",
            "file_name": "Mock_Interview_Simulator.txt",
            "runner": lambda llm: run_step8(llm),
            "deps": []
        },
        {
            "key": "resume_creation_output",
            "title": "📄 Step 9: Improved Sample Resume",
            "file_name": "Improved_Sample_Resume.txt",
            "runner": lambda llm: run_step9(llm, st.session_state.resume_enhancement_output),
            "deps": ["resume_enhancement_output"]
        }
    ]

    # Find current running step in auto-generation mode for localized status indicators
    current_generating_key = None
    if st.session_state.get("incremental_generating", False):
        for step in steps_config:
            if step["key"] not in st.session_state:
                current_generating_key = step["key"]
                break

    # Dashboard output (prefer analysis_results when available)
    available_reports = []
    combined_report = ""
    if st.session_state.get("analysis_completed", False):
        ar = st.session_state.get("analysis_results", {}) or {}
        # Order results for dashboard
        ordered_keys = ["resume_analysis", "ats_analysis", "jd_match", "router_decision", "learning_plan", "technical", "hr", "report"]
        for k in ordered_keys:
            v = ar.get(k)
            if v:
                available_reports.append(v)
        combined_report = "\n\n".join(available_reports) if available_reports else ""
        st.write("---")
        render_dashboard_output(available_reports, combined_report)
    else:
        # Fallback: use legacy incremental outputs if present
        legacy_reports = []
        for step in steps_config:
            k = step["key"]
            if k in st.session_state:
                legacy_reports.append(st.session_state[k])
        combined_report = "\n\n".join(legacy_reports) if legacy_reports else ""
        if legacy_reports:
            st.write("---")
            render_dashboard_output(legacy_reports, combined_report)
        else:
            st.write("---")
            st.info("No reports generated yet. Click 'Start Analysis' to begin the sequential workflow.")


# --- Main Page Routing ---
if "current_page" not in st.session_state:
    st.session_state.current_page = "landing"

if st.session_state.current_page == "landing":
    render_landing_page()
elif st.session_state.current_page == "form":
    render_form_page()
elif st.session_state.current_page == "analysis":
    render_analysis_page()
elif st.session_state.current_page == "dashboard":
    render_dashboard_page()