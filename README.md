# SmartSupport AI

### AI-Powered Customer Support Ticket Classification and Priority Prediction System

SmartSupport AI is a Python-based customer support analytics project. It helps analyze support tickets, understand ticket patterns, and suggest priority levels using a rule-based analyzer. It also includes experimental machine learning models.

## 1. Project Overview

Customer support teams receive many tickets every day. Identifying ticket categories and urgent issues can help organize support activities.

This project explores customer support ticket data and presents useful insights through an interactive dashboard.

## 2. Project Objectives

- Analyze customer support ticket data.
- Clean and preprocess ticket text.
- Explore ticket categories and priority levels.
- Experiment with machine learning classification.
- Suggest ticket priority using text-based rules.
- Display analytics through a Streamlit dashboard.

## 3. Key Features

- **Ticket Analytics:** Displays total tickets and available categories.
- **Category Distribution:** Shows different types of customer issues.
- **Priority Distribution:** Displays Low, Medium, High, and Critical priorities.
- **Channel Analysis:** Analyzes ticket communication channels.
- **Advanced Analytics:** Includes heatmap and ticket status charts.
- **Live Priority Analyzer:** Accepts ticket descriptions and suggests a priority level.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- TF-IDF
- Logistic Regression

## 5. Machine Learning Performance

The experimental models were evaluated using a test dataset.

| Model | Accuracy |
|---|---:|
| Category Classification | 22% |
| Priority Classification | 25.5% |

Baseline accuracy:

- Category Classification: 20%
- Priority Classification: 25%

The results show limited improvement over the baseline. Noisy ticket descriptions and weak relationships between text and labels affect model performance.

These models are experimental and require better-quality training data before practical deployment.

**Note:** The dashboard's live priority analyzer uses rule-based logic, not the trained machine learning model. Its suggestions are illustrative and require human review.

## 6. Project Structure

    FUTURE_ML_02/
    |
    |-- dashboard.py
    |-- inspect_dataset.py
    |-- preprocess_data.py
    |-- train_models.py
    |-- requirements.txt
    |-- .gitignore
    |
    |-- models/
    |   |-- category_model.pkl
    |   |-- priority_model.pkl
    |   |-- tfidf_vectorizer.pkl
    |
    |-- category_distribution.png
    |-- priority_distribution.png
    |-- channel_distribution.png
    |-- ticket_status.png
    |-- category_priority_heatmap.png
    |-- model_performance.png

## 7. Installation and Execution

**Step 1: Clone the repository**

    git clone https://github.com/jebishalily2007-commits/FUTURE_ML_02.git

**Step 2: Open the project folder**

    cd FUTURE_ML_02

**Step 3: Install dependencies**

    pip install -r requirements.txt

**Step 4: Add the dataset**

Place the authorized dataset inside the data folder.

The expected file path is:

    data/support_tickets.csv

**Step 5: Run the dashboard**

    streamlit run dashboard.py

The dashboard will open in your web browser.

## 8. Dataset and Privacy

This project uses a customer support ticket dataset for educational and experimental purposes.

The original dataset is not included in this repository because it contains customer-related personal information.

Users must provide their own authorized dataset to run the dashboard with ticket data.

## 9. Future Enhancements

- Improve dataset quality and label consistency.
- Explore advanced Natural Language Processing techniques.
- Improve classification performance.
- Introduce validated priority policies.
- Add human feedback and review features.
- Deploy the dashboard for demonstration.

## 10. Disclaimer

This project was developed for educational purposes as part of the Future Interns Machine Learning Internship.

The experimental predictions and priority suggestions should not be treated as final business decisions.

## 11. Author

**Jebisha Lily D**

B.Tech - Artificial Intelligence and Data Science

**Internship:** Future Interns - Machine Learning

**GitHub Repository:**

https://github.com/jebishalily2007-commits/FUTURE_ML_02