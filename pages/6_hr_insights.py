import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils.ui_components import load_css
from utils.modeling import get_trained_models_and_metrics
from utils.data_loader import load_data
from utils.preprocessing import preprocess_data

st.set_page_config(page_title="HR Insights | HR Analytics", layout="wide")
load_css()

def main():
    st.markdown('<div class="animated-section"><h1>💡 HR Insights & Recommendations</h1></div>', unsafe_allow_html=True)
    
    with st.spinner("Analyzing model coefficients..."):
        try:
            models, metrics_dict, y_test = get_trained_models_and_metrics()
            lr_model = models.get('Logistic Regression')
            
            df = load_data()
            X_scaled, y, scaler, cols = preprocess_data(df)
            
        except Exception as e:
            st.error(f"Failed to load insights: {e}")
            return
            
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Key Attrition Drivers (Feature Importance)")
        st.markdown("Features pushing employees to leave (positive) vs stay (negative).")
        
        if lr_model:
            coefs = lr_model.coef_[0]
            feature_importance = pd.DataFrame({'Feature': cols, 'Importance': coefs})
            feature_importance = feature_importance.sort_values(by='Importance', key=abs, ascending=False).head(15)
            
            # Color by sign
            feature_importance['Impact'] = np.where(feature_importance['Importance'] > 0, 'Increases Risk', 'Reduces Risk')
            
            fig = px.bar(feature_importance, x='Importance', y='Feature', orientation='h', 
                         color='Impact', color_discrete_map={'Increases Risk': 'var(--accent-color)', 'Reduces Risk': 'var(--primary-color)'},
                         template="plotly_dark")
            fig.update_layout(yaxis={'categoryorder': 'total ascending'}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Logistic Regression model not found.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Top Retention Strategies")
        
        st.markdown("""
        **1. Overtime Management**
        > High overtime is a massive driver for attrition. Implement hard caps on weekly hours and ensure mandatory rest periods.
        
        **2. Career Progression**
        > Employees staying in the same role without promotion are flight risks. Setup clear milestone-based progression paths.
        
        **3. Business Travel Optimization**
        > Frequent travel heavily impacts work-life balance. Offer rotational travel schedules or increase remote work options.
        
        **4. Compensation Adjustments**
        > Review low monthly income brackets compared to industry standards. Small raises significantly improve retention in these brackets.
        """)
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
