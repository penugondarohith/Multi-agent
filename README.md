# Resume-to-Interview Preparation Assistant 🚀

An interactive, AI-powered multi-agent web application built with **Streamlit** and **CrewAI** that automates the process of tailoring your resume and preparing for interviews. By uploading a resume (PDF/DOCX) and entering a target role, company name, and job description, the assistant deploys a team of specialized AI agents to analyze, research, and coach you to success.

---

## ✨ Key Features & Architectural Enhancements

1. **Real-time Incremental Timeline Progress**
   * Instead of a synchronous run that freezes the browser, the application utilizes a state-machine based runner. It executes one agent at a time and calls `st.rerun()`.
   * Displays dynamic status badges (`⏳ Pending` $\rightarrow$ `⟳ Working...` $\rightarrow$ `✓ Completed`/`🚫 Skipped`) in the timeline layout.
   * Updates the UI progress bar dynamically as each step completes.
2. **Orchestrator Router & Dynamic Branching**
   * Feeds the target **Job Role**, target **Job Description (JD)**, and candidate **Resume** to a supervisor Orchestrator Router agent.
   * If **MATCHED**: Executes ATS analysis, JD Match analysis, Technical Interview prep, HR Interview prep, and final report synthesis (bypasses upskilling roadmaps).
   * If **NOT_MATCHED**: Bypasses the technical/HR interview prep and focuses entirely on generating a detailed upskilling study plan and learning roadmap.
3. **Streamlit State & Widget Isolation**
   * Solves widget-binding conflicts (`StreamlitAPIException`) by storing form values under isolated variables (`job_role_val`, `company_name_val`, and `job_description_val`), preventing crashes when switching pages.
4. **NameError & Bottom-level Routing**
   * Shifted the page routing controls to the bottom of the script, ensuring all UI rendering wrappers and agent helper functions are fully parsed and compiled before execution begins.
5. **Premium Glassmorphism SaaS UI**
   * Beautiful card spacing (`2.5rem` height gaps), modern typography, custom-tailored HSL gradient backgrounds, responsive flex card grids, and interactive download buttons.

---

## 🛠️ Required Libraries & Ecosystem

* **`streamlit`**: Frontend and session state management.
* **`crewai`**: Multi-agent collaboration, backstory, goals, tasks, and LLM orchestration.
* **`pdfplumber`**: Extracts raw text from uploaded PDF resumes.
* **`python-docx` (`docx`)**: Parses and extracts plain text paragraphs from DOCX resumes.
* **`nest-asyncio`**: Patches the standard asyncio event loop for running nested async processes inside Streamlit.
* **`concurrent.futures` (`ThreadPoolExecutor`)**: Drives thread pools to safely isolate LiteLLM's event loops from Streamlit's main execution loop.

---

## 🔄 How the Project Works (Detailed Pipeline)

Below is the dynamic execution flow of the multi-agent system:

```mermaid
graph TD
    A[Upload Resume & Inputs] --> B[Text Extraction: pdfplumber / python-docx]
    B --> C[Validate Inputs & Save to Session State]
    C --> D[Redirect to Analysis Timeline Page]
    
    D --> E[Agent 1: Resume Analyzer]
    E --> F[Agent 2: ATS scoring & Keyword Enhancer]
    F --> G[Agent 3: JD Match Analyzer]
    G --> H[Agent 4: Orchestrator Router]
    
    H -->|Matched| I[Agent 5: Technical Interviewer]
    H -->|Matched| J[Agent 6: HR Interviewer]
    H -->|Mismatched| K[Agent 7: Learning Plan Coach]
    
    I & J --> L[Skip learning_plan_agent]
    K --> M[Skip technical & hr interview_agents]
    
    L & M --> N[Agent 8: Final Report Synthesizer]
    N --> O[Redirect to Candidate Dashboard]
    O --> P[Compile Downloadable Reports & Stats]
```

### Step 1: Input and Configuration
* The user inputs their **OpenRouter API Key** (starts with `sk-or-...`).
* Selects a model option (e.g., Llama 3.3 70B, Gemini 2.5 Flash, DeepSeek Chat, Claude 3.5 Sonnet).
* Uploads their resume and enters their Target Job Role, target Company, and target Job Description.

### Step 2: Text Extraction & State Storage
* The app programmatically saves the file and extracts raw text via `pdfplumber` (for PDFs) or `python-docx` (for Word documents).
* Extracted content and inputs are stored in non-widget session state parameters (`job_role_val`, etc.) to survive page transitions.

### Step 3: Incremental State Runner
* The app redirects to `"analysis"`, displaying a progress bar and the workflow timeline with `Pending` badges.
* The runner selects the next pending step, sets its status to `"running"` (shows `⟳ Working...` with loading spinner), and triggers `st.rerun()`.
* On the rerun, it executes the Crew AI agent task inside a `ThreadPoolExecutor` (bypassing asyncio loop conflicts) and updates the status to `"completed"` or `"skipped"`.

### Step 4: Final Synthesis & Dashboard
* Once all steps are complete, the **Final Report Agent** synthesizes recommendations and a 30-day plan.
* The app redirects to `"dashboard"`, rendering interactive tabs for HR questions, Technical questions, upskilling roadmap details, download buttons, and readiness scoring metrics.

---

## 🧠 Specialized AI Agents & How They Work

The system uses a team of 8 specialized, collaborative agents. Each agent has a custom backstory, role definition, and target goal:

1. **Resume Analyzer Agent** (`run_step1`)
   * **Role**: Senior ATS Consultant.
   * **Goal**: Analyze resume content, layout, strengths, weaknesses, and certifications.
   * **Operation**: Evaluates the raw resume text against the target job role and job description to identify general profile highlights, areas of concern, and potential certifications.

2. **ATS Scoring & Keyword Enhancer** (`run_step4`)
   * **Role**: Resume Enhancement Expert.
   * **Goal**: Maximize ATS parsing success and keyword matching.
   * **Operation**: Identifies missing search keywords and provides a rewrite guide, including a polished summary, custom project bullets, and technical skills formatting.

3. **JD Match Analyzer** (`run_step3`)
   * **Role**: JD Match Analyzer.
   * **Goal**: Compare resume keywords directly against target Job Description skills.
   * **Operation**: Calculates a precise matching percentage score, highlights critical missing tech stack criteria, and outlines matching items.

4. **Orchestrator Router** (`run_router_agent`)
   * **Role**: Orchestrator Router.
   * **Goal**: Evaluate general candidate eligibility based on target Job Role, target JD, and Resume.
   * **Operation**: Compares skills and qualifications against a 70% threshold. Outputs a single word decision (`MATCHED` or `NOT_MATCHED`) which branches the subsequent execution flow.

5. **Learning Plan Coach** (`run_learning_plan_agent`)
   * **Role**: Learning Plan Coach.
   * **Goal**: Build a detailed upskilling study guide and roadmap.
   * **Operation**: Triggers only when the Orchestrator Router outputs `NOT_MATCHED`. Creates a 30-60-90 day schedule focusing on technical resource materials, projects, and growth guides to bridge candidate gaps.

6. **Technical Interviewer** (`run_step6`)
   * **Role**: Technical Interviewer.
   * **Goal**: Generate role-specific technical questions.
   * **Operation**: Triggers only when the Orchestrator Router outputs `MATCHED`. Generates 5 technical, coding, or system design interview prompts matching company standards, providing model answers.

7. **HR Interviewer** (`run_step5`)
   * **Role**: HR Interviewer.
   * **Goal**: Create behavioral and fit-focused interview guides.
   * **Operation**: Triggers only when the Orchestrator Router outputs `MATCHED`. Generates 5 company-culture specific behavioral questions (e.g., STAR format prompts) and response guides.

8. **Final Report Agent** (`run_step7`)
   * **Role**: Interview Coach.
   * **Goal**: Synthesize all agent outcomes into a ready-to-use consolidated report.
   * **Operation**: Integrates ATS analyzer, JD matcher, and upskilling/interview prep outputs to compile a readiness score, matched/missing skill grids, and downloadable text reports.

---

## 📦 Setup & Installation

### Prerequisites
* Python 3.10 or Python 3.11 (CrewAI is fully supported on these versions).
* An **OpenRouter API Key** (get one at [openrouter.ai/keys](https://openrouter.ai/keys)).

### Installation Steps

1. **Clone the repository** and navigate to your project directory.
2. **Create a virtual environment**:
   ```bash
   # Windows PowerShell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   
   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Launch the Streamlit Web Application**:
   ```bash
   streamlit run Multi-Agent-Placement.py
   ```

### Running a Test Analysis
1. Open the application at the local address printed in the terminal (usually `http://localhost:8501/`).
2. Click **Start Analysis** on the landing page.
3. Paste your OpenRouter API Key.
4. Input details:
   - **Target Role**: `Software Engineer`
   - **Company Name**: `Google`
   - **Upload Resume**: Upload a PDF/DOCX developer resume (you can use `dummy_resume.docx` in the workspace).
   - **Job Description**: Paste a standard backend developer job posting.
5. Click **Start Analysis** to launch the dynamic agents! Watch the badges update in real-time as each agent runs.

---

## 📁 File Structure

* **`Multi-Agent-Placement.py`**: Main application code managing Streamlit layout pages, session states, incremental execution engine, and agent configurations.
* **`requirements.txt`**: List of required packages (Streamlit, CrewAI, docx parsing, and async helpers).
* **`dummy_resume.docx`**: Test resume generated programmatically for verification.
* **`create_dummy_resume.py`**: Helper script to generate a `.docx` resume containing custom skills.
