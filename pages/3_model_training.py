import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
from utils.data_loader import load_data
from utils.preprocessing import preprocess_data, get_train_test_split
from utils.modeling import train_and_save_models, load_trained_model, evaluate_model, get_trained_models_and_metrics
from utils.ui_components import load_css, section_header

st.set_page_config(page_title="Model Training | HR Analytics", layout="wide")
load_css()

def main():
    st.markdown('<div class="animated-section"><h1>🧠 Model Training & Evaluation</h1></div>', unsafe_allow_html=True)
    
    with st.spinner("Training models and calculating metrics..."):
        try:
            models, metrics_dict, y_test = get_trained_models_and_metrics()
        except Exception as e:
            st.error(f"Failed to train models: {e}")
            return
            
    st.markdown("""
    <div class="glass-card animated-section">
        <p style="color: var(--text-muted);">
            We train three distinct models to predict employee attrition. 
            Select a model below to view its specific performance metrics.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    model_choice = st.selectbox("Select Model", list(models.keys()))
    
    if model_choice:
        metrics = metrics_dict[model_choice]
        
        # Display high-level metrics
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Performance Metrics")
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
        col2.metric("Precision", f"{metrics['Precision']:.4f}")
        col3.metric("Recall", f"{metrics['Recall']:.4f}")
        col4.metric("F1-Score", f"{metrics['F1-Score']:.4f}")
        col5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        col_charts1, col_charts2 = st.columns(2)
        
        with col_charts1:
            st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
            st.subheader("Confusion Matrix")
            cm = metrics['Confusion Matrix']
            fig = ff.create_annotated_heatmap(z=cm, x=['Predicted No', 'Predicted Yes'], y=['Actual No', 'Actual Yes'], colorscale='Purp')
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='white'))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_charts2:
            st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
            st.subheader("Classification Report")
            cr = metrics['Classification Report']
            cr_df = pd.DataFrame(cr).transpose().drop('support', axis=1, errors='ignore').round(3)
            fig = ff.create_annotated_heatmap(z=cr_df.values, x=cr_df.columns.tolist(), y=cr_df.index.tolist(), colorscale='teal')
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='white'))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
