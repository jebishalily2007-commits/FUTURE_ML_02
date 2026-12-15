
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json
import os
import re

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="SmartSupport AI",
    page_icon="🎧",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #F5F7FB;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #172554;
}
.sub-title {
    color: #64748B;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# PATHS
# --------------------------------------------------
DATA_PATH = "data/cleaned_support_tickets.csv"
CATEGORY_MODEL_PATH = "models/category_model.pkl"
PRIORITY_MODEL_PATH = "models/priority_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"
EVALUATION_PATH = "reports/model_evaluation.json"

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------
@st.cache_resource
def load_models():
    category_model = joblib.load(CATEGORY_MODEL_PATH)
    priority_model = joblib.load(PRIORITY_MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return category_model, priority_model, vectorizer


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


@st.cache_data
def load_evaluation():
    if os.path.exists(EVALUATION_PATH):
        with open(EVALUATION_PATH, "r") as file:
            return json.load(file)
    return None


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------
def predict_ticket(ticket, category_model, priority_model, vectorizer):

    cleaned = clean_text(ticket)
    vector = vectorizer.transform([cleaned])

    category = category_model.predict(vector)[0]
    priority = priority_model.predict(vector)[0]

    category_score = (
        category_model.predict_proba(vector).max() * 100
    )

    priority_score = (
        priority_model.predict_proba(vector).max() * 100
    )

    return category, priority, category_score, priority_score


# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown(
    '<p class="main-title">🎧 SmartSupport AI</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">AI-Powered Customer Support '
    'Ticket Classification & Priority Prediction System</p>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# LOAD RESOURCES
# --------------------------------------------------
try:
    category_model, priority_model, vectorizer = load_models()
    df = load_dataset()
    evaluation = load_evaluation()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("🎧 SmartSupport AI")
st.sidebar.caption("Customer Support Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Live Ticket Analyzer",
        "Model Evaluation",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Future Interns | Machine Learning Internship")


# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------
if page == "Dashboard Overview":

    st.subheader("📊 Support Ticket Overview")

    if df is not None:

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Tickets", f"{len(df):,}")

        with col2:
            st.metric("Ticket Categories", df["Ticket Type"].nunique())

        with col3:
            st.metric("Priority Levels", df["Ticket Priority"].nunique())

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Ticket Category Distribution")

            counts = df["Ticket Type"].value_counts()

            fig, ax = plt.subplots(figsize=(8, 4))
            counts.plot(kind="bar", ax=ax)
            ax.set_xlabel("Category")
            ax.set_ylabel("Number of Tickets")
            ax.tick_params(axis="x", rotation=25)
            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

        with col2:
            st.markdown("#### Ticket Priority Distribution")

            counts = df["Ticket Priority"].value_counts()

            fig, ax = plt.subplots(figsize=(8, 4))
            counts.plot(kind="bar", ax=ax)
            ax.set_xlabel("Priority")
            ax.set_ylabel("Number of Tickets")
            ax.tick_params(axis="x", rotation=0)
            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

    else:
        st.warning(
            "Cleaned dataset is unavailable. "
            "Prediction and model evaluation can still be used."
        )

    st.divider()
    st.markdown("#### Model Performance Snapshot")

    if evaluation:

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Category Accuracy",
                f"{evaluation['category']['accuracy'] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Priority Accuracy",
                f"{evaluation['priority']['accuracy'] * 100:.2f}%"
            )

    else:
        st.info("Model evaluation report is unavailable.")


# --------------------------------------------------
# LIVE TICKET ANALYZER
# --------------------------------------------------
elif page == "Live Ticket Analyzer":

    st.subheader("🤖 Live Customer Ticket Analyzer")

    st.write(
        "Enter a customer complaint to generate "
        "AI-based category and priority suggestions."
    )

    ticket = st.text_area(
        "Customer Complaint",
        height=150,
        placeholder=(
            "Example: I was charged twice for my subscription "
            "and need help with the extra payment."
        )
    )

    if st.button("Analyze Ticket", type="primary"):

        if not ticket.strip():
            st.warning("Please enter a customer complaint.")

        elif not clean_text(ticket):
            st.warning("Please enter meaningful English text.")

        else:
            category, priority, category_score, priority_score = (
                predict_ticket(
                    ticket,
                    category_model,
                    priority_model,
                    vectorizer
                )
            )

            st.success("Ticket Analysis Completed!")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Predicted Category")
                st.subheader(category)
                st.metric(
                    "Category Model Score",
                    f"{category_score:.2f}%"
                )

            with col2:
                st.markdown("#### Predicted Priority")
                st.subheader(priority)
                st.metric(
                    "Priority Model Score",
                    f"{priority_score:.2f}%"
                )

            st.session_state.setdefault("history", [])

            st.session_state["history"].insert(
                0,
                {
                    "Ticket": ticket,
                    "Category": category,
                    "Priority": priority
                }
            )

            st.warning(
                "Experimental predictions: model scores are not "
                "probabilities of correctness. Always verify "
                "the suggested category and priority manually."
            )

    if st.session_state.get("history"):

        st.divider()
        st.markdown("#### Recent Prediction History")

        history_df = pd.DataFrame(
            st.session_state["history"]
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear Prediction History"):
            st.session_state["history"] = []
            st.rerun()


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------
elif page == "Model Evaluation":

    st.subheader("📈 Machine Learning Model Evaluation")

    if evaluation:

        for key, title in [
            ("category", "Ticket Category Model"),
            ("priority", "Ticket Priority Model")
        ]:

            result = evaluation[key]

            st.markdown(f"#### {title}")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Accuracy",
                f"{result['accuracy'] * 100:.2f}%"
            )

            col2.metric(
                "Precision",
                f"{result['precision_weighted'] * 100:.2f}%"
            )

            col3.metric(
                "Recall",
                f"{result['recall_weighted'] * 100:.2f}%"
            )

            col4.metric(
                "F1 Score",
                f"{result['f1_weighted'] * 100:.2f}%"
            )

            with st.expander("View Classification Report"):
                report = pd.DataFrame(
                    result["classification_report"]
                ).transpose()

                st.dataframe(
                    report.round(3),
                    use_container_width=True
                )

            with st.expander("View Confusion Matrix"):

                cm = result["confusion_matrix"]
                labels = result["class_labels"]

                fig, ax = plt.subplots(figsize=(7, 5))

                ax.imshow(cm, interpolation="nearest")

                ax.set_title(f"{title} - Confusion Matrix")
                ax.set_xlabel("Predicted Label")
                ax.set_ylabel("Actual Label")

                ax.set_xticks(range(len(labels)))
                ax.set_yticks(range(len(labels)))

                ax.set_xticklabels(labels, rotation=30, ha="right")
                ax.set_yticklabels(labels)

                for i in range(len(labels)):
                    for j in range(len(labels)):
                        ax.text(j, i, cm[i][j],
                                ha="center", va="center")

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.divider()

        st.warning(
            "The current dataset has quality limitations and "
            "the model accuracy is low. Predictions are experimental "
            "and require human verification."
        )

    else:
        st.error("Evaluation report not found.")


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------
elif page == "About Project":

    st.subheader("ℹ️ About SmartSupport AI")

    st.write("""
    SmartSupport AI is a machine learning-based customer
    support ticket analysis application.

    **Main Features**

    - Automated ticket category classification.
    - Customer ticket priority prediction.
    - TF-IDF text feature extraction.
    - Logistic Regression classification models.
    - Model evaluation and confusion matrix visualization.
    - Live customer complaint analysis.
    - Prediction history during the current session.

    **Technology Stack**

    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Matplotlib
    """)

    st.info(
        "This project is an experimental academic prototype. "
        "Human review is necessary before taking customer support actions."
    )

st.divider()

st.caption(
    "SmartSupport AI | Future Interns - Machine Learning Internship | 2026"
)
