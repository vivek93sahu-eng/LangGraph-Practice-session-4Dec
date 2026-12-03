import os
import streamlit as st
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Candidate Screening",
    page_icon="🧑‍💼",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main { background-color: #f7f9fc; }
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        .hero {
            padding: 1.5rem 1.8rem;
            border-radius: 16px;
            background: linear-gradient(120deg, #172554, #2563eb);
            color: white;
            margin-bottom: 1.5rem;
        }
        .hero h1 { color: white; margin-bottom: .3rem; }
        .hero p { color: #dbeafe; margin-bottom: 0; }
        div[data-testid="stMetric"] {
            background: white;
            border: 1px solid #e5e7eb;
            padding: 1rem;
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>🧑‍💼 AI Candidate Screening</h1>
        <p>Intelligent first-stage screening powered by OpenAI and LangGraph</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# LangGraph workflow
# ---------------------------------------------------------
class State(TypedDict, total=False):
    application: str
    experience_level: str
    skill_match: str
    response: str


@st.cache_resource
def build_screening_app():
    """Create and compile the candidate-screening LangGraph workflow."""
    api_key = os.getenv("OPENAI_API_KEY")

    # Streamlit Community Cloud secrets are also supported.
    if not api_key:
        try:
            api_key = st.secrets.get("OPENAI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError(
            "OpenAI API key not found. Add OPENAI_API_KEY to your environment "
            "or Streamlit secrets."
        )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=api_key,
    )

    def categorize_experience(state: State) -> State:
        prompt = ChatPromptTemplate.from_template(
            """
            Classify the candidate's overall professional experience into exactly
            one of these categories: Entry-level, Mid-level, or Senior-level.

            Return only the category name, with no explanation.

            Candidate application:
            {application}
            """
        )
        result = (prompt | llm).invoke(
            {"application": state["application"]}
        ).content.strip()

        # Normalize the model output to the workflow's expected labels.
        normalized = result.lower()
        if "senior" in normalized:
            level = "Senior-level"
        elif "mid" in normalized:
            level = "Mid-level"
        else:
            level = "Entry-level"

        return {"experience_level": level}

    def assess_skillset(state: State) -> State:
        prompt = ChatPromptTemplate.from_template(
            """
            Assess whether the candidate's application demonstrates skills
            suitable for a Python Developer role.

            Return exactly one of these labels:
            Match
            No Match

            Return no explanation.

            Candidate application:
            {application}
            """
        )
        result = (prompt | llm).invoke(
            {"application": state["application"]}
        ).content.strip()

        skill_match = "Match" if result.lower().startswith("match") and not result.lower().startswith("no match") else "No Match"
        return {"skill_match": skill_match}

    def schedule_hr_interview(state: State) -> State:
        return {
            "response": "Candidate has been shortlisted for an HR interview."
        }

    def escalate_to_recruiter(state: State) -> State:
        return {
            "response": (
                "Candidate has senior-level experience but doesn't match "
                "the required job skills. Escalated to recruiter."
            )
        }

    def reject_application(state: State) -> State:
        return {
            "response": "Candidate doesn't meet the job requirements and has been rejected."
        }

    def route_app(state: State) -> str:
        if state["skill_match"] == "Match":
            return "schedule_hr_interview"
        if state["experience_level"] == "Senior-level":
            return "escalate_to_recruiter"
        return "reject_application"

    workflow = StateGraph(State)

    workflow.add_node("categorize_experience", categorize_experience)
    workflow.add_node("assess_skillset", assess_skillset)
    workflow.add_node("schedule_hr_interview", schedule_hr_interview)
    workflow.add_node("escalate_to_recruiter", escalate_to_recruiter)
    workflow.add_node("reject_application", reject_application)

    workflow.add_edge(START, "categorize_experience")
    workflow.add_edge("categorize_experience", "assess_skillset")

    workflow.add_conditional_edges(
        "assess_skillset",
        route_app,
        {
            "schedule_hr_interview": "schedule_hr_interview",
            "escalate_to_recruiter": "escalate_to_recruiter",
            "reject_application": "reject_application",
        },
    )

    workflow.add_edge("schedule_hr_interview", END)
    workflow.add_edge("escalate_to_recruiter", END)
    workflow.add_edge("reject_application", END)

    return workflow.compile()


def run_candidate_screening(application: str) -> dict:
    screening_app = build_screening_app()
    result = screening_app.invoke({"application": application})
    return {
        "experience_level": result["experience_level"],
        "skill_match": result["skill_match"],
        "response": result["response"],
    }


# ---------------------------------------------------------
# Streamlit interface
# ---------------------------------------------------------
st.subheader("Candidate application")
st.write(
    "Paste the candidate's resume summary, experience, and technical skills below."
)

with st.form("candidate_screening_form"):
    application_text = st.text_area(
        "Application details",
        height=240,
        placeholder=(
            "Example: I have 5 years of experience in software development. "
            "I have worked with Python, Django, REST APIs, SQL, and Git..."
        ),
    )
    submitted = st.form_submit_button(
        "🔍 Screen Candidate",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not application_text.strip():
        st.warning("Please enter the candidate's application details first.")
    else:
        try:
            with st.spinner("AI is reviewing the candidate application..."):
                results = run_candidate_screening(application_text.strip())

            st.success("Candidate screening completed.")

            st.subheader("Screening results")
            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Experience Level",
                    results["experience_level"],
                )

            with col2:
                st.metric(
                    "Python Skill Match",
                    results["skill_match"],
                )

            st.markdown("### Final recruitment decision")
            decision = results["response"]

            if "shortlisted" in decision.lower():
                st.success("✅ " + decision)
            elif "escalated" in decision.lower():
                st.warning("⚠️ " + decision)
            else:
                st.error("❌ " + decision)

            with st.expander("View submitted application"):
                st.write(application_text)

        except Exception as exc:
            st.error(f"Screening could not be completed: {exc}")
            st.info(
                "Check that your OpenAI API key is configured and that all "
                "dependencies are installed."
            )

st.divider()
st.caption(
    "AI-generated screening is an initial aid only. A human recruiter should "
    "review applications and make final hiring decisions."
)
