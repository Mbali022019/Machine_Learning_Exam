import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# =========================
# 🎨 Glassmorphic Styling
# =========================
st.markdown("""
<style>
.stApp {
    background: rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 15px;
    border: 1px solid rgba(255, 255, 255, 0.3);
}
.main {
    color: #222;
    font-family: 'Poppins', sans-serif;
}
</style>
""", unsafe_allow_html=True)

# =========================
# 📥 Load Data
# =========================
@st.cache_data
def load_data():
    return pd.read_pickle("merged_df.pkl")

merged_df = load_data()

# =========================
# 🧭 Sidebar Menu & Filters
# =========================
st.sidebar.title("🧭 Navigation")
view = st.sidebar.radio(
    "Select View:",
    ["EDA View", "Classification View", "Explainability View", "Policy Notes"]
)

st.sidebar.header("🔍 Filters")

industries = merged_df['q316previndustry'].dropna().unique().tolist()
education_levels = merged_df['q17education'].dropna().unique().tolist()
provinces = merged_df['province'].dropna().unique().tolist()

selected_industry = st.sidebar.selectbox("Industry", ["All"] + industries)
selected_education = st.sidebar.selectbox("Education", ["All"] + education_levels)
selected_province = st.sidebar.selectbox("Province", ["All"] + provinces)
age_range = st.sidebar.slider("Age Range", 15, 65, (18, 45))

filtered_df = merged_df.copy()
if selected_industry != "All":
    filtered_df = filtered_df[filtered_df['q316previndustry'] == selected_industry]
if selected_education != "All":
    filtered_df = filtered_df[filtered_df['q17education'] == selected_education]
if selected_province != "All":
    filtered_df = filtered_df[filtered_df['province'] == selected_province]
filtered_df = filtered_df[(filtered_df['age'] >= age_range[0]) & (filtered_df['age'] <= age_range[1])]

# =========================
# 📊 EDA VIEW
# =========================
if view == "EDA View":
    st.title("📊 Exploratory Data Analysis")

    col1, col2 = st.columns(2)
    col1.metric("Sample Size", len(filtered_df))
    col2.metric("Average Automation Probability", round(filtered_df['automation_probability'].mean(), 3))

    fig1 = px.histogram(filtered_df, x='automation_probability', nbins=30, title="Automation Probability Distribution")
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.box(filtered_df, x='q17education', y='automation_probability', title="Risk by Education Level")
    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.bar(
        filtered_df.groupby('q316previndustry')['automation_probability'].mean().reset_index(),
        x='q316previndustry', y='automation_probability', title="Average Risk by Industry"
    )
    st.plotly_chart(fig3, use_container_width=True)

# =========================
# 🤖 CLASSIFICATION VIEW
# =========================
elif view == "Classification View":
    st.title("🤖 Job Risk Classification Model")

    df = filtered_df[['q3203jobads', 'q316previndustry', 'q17education', 'age', 'q13gender', 'automation_probability', 'q410incometax']].copy()
    df = df.dropna(subset=['automation_probability'])
    df = df.rename(columns={
        'q3203jobads': 'Occupation',
        'q316previndustry': 'Industry',
        'q17education': 'Education',
        'age': 'Age',
        'q13gender': 'Gender',
        'automation_probability': 'Automation_Probability',
        'q410incometax': 'Salary'
    })

    for col in ['Age', 'Salary']:
        if df[col].isna().all():
            df[col] = 0
        else:
            df[col].fillna(df[col].median(), inplace=True)

    df['High_Risk'] = (df['Automation_Probability'] > 0.5).astype(int)

    for col in ['Occupation', 'Industry', 'Education', 'Gender']:
        df[col] = df[col].astype(str)
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    X = df[['Occupation', 'Industry', 'Education', 'Age', 'Gender', 'Salary']]
    y = df['High_Risk']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.subheader(f"✅ Model Accuracy: {round(acc*100,2)}%")
    st.text(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion Matrix")
    st.plotly_chart(fig_cm, use_container_width=True)

# =========================
# 🧩 EXPLAINABILITY VIEW
# =========================
elif view == "Explainability View":
    st.title("🧩 Explainability Panel")

    df = filtered_df.dropna(subset=['automation_probability'])
    if len(df) < 100:
        st.warning("Not enough data for explainability on this subset.")
    else:
        df = df.rename(columns={'automation_probability': 'Automation_Probability'})
        features = ['q17education', 'age', 'q13gender', 'q410incometax']
        X = df[features].fillna(0)
        y = (df['Automation_Probability'] > 0.5).astype(int)

        model = RandomForestClassifier(random_state=42)
        model.fit(X, y)

        importance = pd.DataFrame({'Feature': features, 'Importance': model.feature_importances_}).sort_values(by='Importance', ascending=False)
        fig_imp = px.bar(importance, x='Feature', y='Importance', title="Feature Importance")
        st.plotly_chart(fig_imp, use_container_width=True)

# =========================
# 🧭 POLICY NOTES
# =========================
elif view == "Policy Notes":
    st.title("📜 Policy Notes")
    st.markdown("""
    ### Summary for Policymakers
    - **Higher-risk groups:** Clerical and routine administrative jobs show elevated automation probabilities.  
    - **Lower-risk groups:** Professional and technical roles (especially requiring tertiary education) remain resilient.  
    - **Regional trends:** Urban provinces display slightly higher automation exposure due to concentration of finance and service sectors.  
    - **Recommendations:**
        1. Invest in **digital re-skilling** for clerical and administrative workers.  
        2. Encourage **STEM and data literacy** in vocational programs.  
        3. Support SMEs in adopting **human–AI collaboration** tools, not full automation.  
    """)

