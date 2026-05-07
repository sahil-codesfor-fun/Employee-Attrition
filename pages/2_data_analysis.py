import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from utils.data_loader import load_data
from utils.preprocessing import preprocess_data
from utils.modeling import calculate_vif
from utils.ui_components import load_css, section_header, show_tooltip

st.set_page_config(page_title="Data Analysis | HR Analytics", layout="wide")
load_css()

def main():
    st.markdown('<div class="animated-section"><h1>🔍 Exploratory Data Analysis</h1></div>', unsafe_allow_html=True)
    
    df = load_data()
    if df is None:
        return
        
    tab1, tab2, tab3 = st.tabs(["Dataset Preview", "Statistical Analysis", "Data Preprocessing"])
    
    with tab1:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Raw Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Data Types**")
            st.dataframe(df.dtypes.astype(str).reset_index().rename(columns={"index": "Feature", 0: "Type"}))
        with col2:
            st.markdown("**Missing Values Check**")
            missing = df.isnull().sum()
            st.dataframe(missing[missing > 0].reset_index().rename(columns={"index": "Feature", 0: "Missing Values"}) if missing.sum() > 0 else pd.DataFrame({"Status": ["No Missing Values Found!"]}))
        st.markdown('</div>', unsafe_allow_html=True)
        
    with tab2:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Correlation Heatmap")
        st.markdown("Understanding the linear relationship between numerical features.")
        
        numeric_df = df.select_dtypes(include=['int64', 'float64'])
        corr = numeric_df.corr()
        
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="Purp", template="plotly_dark")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        st.subheader("Variance Inflation Factor (VIF)")
        st.markdown("Checking for multicollinearity among numerical features. High VIF (>10) indicates high collinearity.")
        
        with st.spinner("Calculating VIF..."):
            vif_data = calculate_vif(numeric_df.dropna())
            st.dataframe(vif_data, use_container_width=True)
            
        st.markdown('</div>', unsafe_allow_html=True)
        
    with tab3:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Preprocessing Steps")
        
        st.markdown("""
        **1. Handling Categorical Data:**
        Features like `BusinessTravel`, `Department`, and `EducationField` are categorical. We use **One-Hot Encoding** to convert them into numerical format suitable for Machine Learning models.
        
        **2. Target Variable:**
        `Attrition` is our target variable. We map `Yes` -> 1 and `No` -> 0.
        
        **3. Feature Scaling:**
        We use `StandardScaler` to normalize numerical features so they have a mean of 0 and a standard deviation of 1. This is particularly important for models like Logistic Regression and Discriminant Analysis.
        """)
        
        with st.expander("View Preprocessed Data Shape"):
            try:
                X_scaled, y, scaler, cols = preprocess_data(df)
                st.write(f"**Original Shape:** {df.shape}")
                st.write(f"**Preprocessed Features Shape:** {X_scaled.shape}")
                st.dataframe(X_scaled.head())
            except Exception as e:
                st.error(f"Error during preprocessing preview: {e}")
                
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
