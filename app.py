import streamlit as st
from utils.ui_components import load_css

st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
load_css()

def main():
    st.markdown("""
        <div class="animated-section" style="text-align: center; margin-top: 2rem; margin-bottom: 3rem;">
            <h1 style="font-size: 4rem; background: linear-gradient(to right, var(--primary-color), var(--accent-color)); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                SmartHR Analytics
            </h1>
            <h3 style="color: var(--text-muted); font-weight: 300;">Predicting Employee Attrition with Machine Learning</h3>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        <div class="glass-card animated-section" style="height: 100%;">
            <h3>Project Overview 🎯</h3>
            <p style="color: var(--text-muted); font-size: 1.1rem; line-height: 1.6;">
                Welcome to the <strong>Employee Attrition Prediction Platform</strong>. This data-driven solution leverages advanced Machine Learning techniques (Logistic Regression, Linear Discriminant Analysis, and Quadratic Discriminant Analysis) to identify key drivers of employee turnover.
            </p>
            <p style="color: var(--text-muted); font-size: 1.1rem; line-height: 1.6;">
                Our goal is to provide HR departments with actionable insights to improve retention strategies, enhance workplace satisfaction, and reduce recruitment costs.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="glass-card animated-section" style="height: 100%; animation-delay: 0.2s;">
            <h3>Objectives 🚀</h3>
            <ul style="color: var(--text-muted); font-size: 1.1rem; line-height: 1.8;">
                <li><strong>Predict Attrition:</strong> Accurately forecast whether an employee is likely to leave.</li>
                <li><strong>Discover Patterns:</strong> Identify critical factors (income, work-life balance, etc.) contributing to turnover.</li>
                <li><strong>Compare Models:</strong> Evaluate different statistical models to find the most robust predictor.</li>
                <li><strong>Actionable Insights:</strong> Generate personalized retention recommendations.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="glass-card animated-section" style="animation-delay: 0.4s;">
        <h3 style="text-align: center; margin-bottom: 2rem;">Application Workflow 🔄</h3>
        <div style="display: flex; justify-content: space-between; text-align: center; flex-wrap: wrap;">
            <div style="flex: 1; padding: 1rem; min-width: 150px;">
                <div style="font-size: 2.5rem; margin-bottom: 1rem;">📊</div>
                <h4 style="color: var(--primary-color);">1. Dashboard</h4>
                <p style="color: var(--text-muted); font-size: 0.9rem;">Overview of company workforce metrics.</p>
            </div>
            <div style="flex: 1; padding: 1rem; min-width: 150px;">
                <div style="font-size: 2.5rem; margin-bottom: 1rem;">🔍</div>
                <h4 style="color: var(--secondary-color);">2. Data Analysis</h4>
                <p style="color: var(--text-muted); font-size: 0.9rem;">Exploratory data analysis & statistical tests.</p>
            </div>
            <div style="flex: 1; padding: 1rem; min-width: 150px;">
                <div style="font-size: 2.5rem; margin-bottom: 1rem;">🧠</div>
                <h4 style="color: var(--accent-color);">3. ML Training</h4>
                <p style="color: var(--text-muted); font-size: 0.9rem;">Train and evaluate predictive models.</p>
            </div>
            <div style="flex: 1; padding: 1rem; min-width: 150px;">
                <div style="font-size: 2.5rem; margin-bottom: 1rem;">🔮</div>
                <h4 style="color: var(--success-color);">4. Prediction</h4>
                <p style="color: var(--text-muted); font-size: 0.9rem;">Individual & Batch predictions with PDF export.</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
