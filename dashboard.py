
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re

# PAGE CONFIGURATION
st.set_page_config(
    page_title="SmartSupport AI",
    page_icon="🎧",
    layout="wide"
)

# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #F5F7FB;
}
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #172554;
}
.sub-title {
    color: #64748B;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown('<p class="main-title">🎧 SmartSupport AI</p>',
            unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">AI-Powered Customer Support '
    'Ticket Classification & Priority Prediction</p>',
    unsafe_allow_html=True
)

st.divider()

# LOAD DATASET
DATA_PATH = "data/support_tickets.csv"

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)

    st.subheader("📊 Support Ticket Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Tickets", f"{len(df):,}")

    with col2:
        st.metric("Ticket Categories", df["Ticket Type"].nunique())

    with col3:
        st.metric("Priority Levels", df["Ticket Priority"].nunique())

    st.divider()

    # CATEGORY ANALYSIS
    st.subheader("Ticket Category Distribution")

    category_counts = df["Ticket Type"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(x=category_counts.index,
                y=category_counts.values, ax=ax)

    ax.set_xlabel("Ticket Category")
    ax.set_ylabel("Number of Tickets")
    ax.tick_params(axis="x", rotation=20)

    st.pyplot(fig)
    plt.close(fig)

    # PRIORITY ANALYSIS
    st.subheader("Ticket Priority Distribution")

    priority_counts = df["Ticket Priority"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(x=priority_counts.index,
                y=priority_counts.values, ax=ax)

    ax.set_xlabel("Priority")
    ax.set_ylabel("Number of Tickets")

    st.pyplot(fig)
    plt.close(fig)

    # CHANNEL ANALYSIS
    st.subheader("Customer Support Channels")

    channel_counts = df["Ticket Channel"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(x=channel_counts.index,
                y=channel_counts.values, ax=ax)

    ax.set_xlabel("Support Channel")
    ax.set_ylabel("Number of Tickets")

    st.pyplot(fig)
    plt.close(fig)

else:
    st.error("Dataset not found. Check data/support_tickets.csv")

st.divider()

# PRIORITY DETECTION
def predict_priority(ticket_text):

    text = ticket_text.lower()

    critical_keywords = [
        "system down", "complete outage",
        "data breach", "security breach",
        "payment failure", "service unavailable"
    ]

    high_keywords = [
        "urgent", "not working",
        "unable to access", "data loss",
        "account locked", "multiple failures"
    ]

    medium_keywords = [
        "error", "issue", "problem",
        "slow", "incorrect"
    ]

    if any(word in text for word in critical_keywords):
        return "Critical"
    elif any(word in text for word in high_keywords):
        return "High"
    elif any(word in text for word in medium_keywords):
        return "Medium"
    else:
        return "Low"


# LIVE TICKET ANALYZER
st.divider()
st.subheader("🤖 Live Customer Ticket Analyzer")

ticket = st.text_area(
    "Enter your customer support complaint:",
    placeholder="Example: My payment failed and I cannot access my account urgently..."
)

if st.button("Analyze Ticket", type="primary"):

    if ticket.strip():

        priority = predict_priority(ticket)

        st.success("Ticket Analysis Completed!")

        st.write("**Suggested Priority:**", priority)

        st.info(
            "Priority is based on illustrative keyword rules. "
            "Human review is recommended."
        )

    else:
        st.warning("Please enter a customer complaint.")

st.divider()

# MODEL PERFORMANCE
st.subheader("📈 Machine Learning Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Category Model Accuracy", "22%")

with col2:
    st.metric("Priority Model Accuracy", "25.5%")

st.warning(
    "The trained models have low accuracy because of dataset "
    "quality limitations. Predictions are experimental and "
    "should not be used without human review."
)

st.caption("SmartSupport AI | Future Interns - Machine Learning Internship")
st.divider()

st.subheader("📊 Advanced Analytics")

st.write("Category vs Priority Analysis")
st.image("category_priority_heatmap.png")

st.write("Ticket Status Analysis")
st.image("ticket_status.png")

st.write("Model Performance Comparison")
st.image("model_performance.png")