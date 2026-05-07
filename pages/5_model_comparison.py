import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.ui_components import load_css
from utils.modeling import get_trained_models_and_metrics

st.set_page_config(page_title="Model Comparison | HR Analytics", layout="wide")
load_css()

def main():
    st.markdown('<div class="animated-section"><h1>⚖️ Model Comparison</h1></div>', unsafe_allow_html=True)
    
    with st.spinner("Loading metrics for comparison..."):
        try:
            models, metrics_dict, y_test = get_trained_models_and_metrics()
        except Exception as e:
            st.error(f"Failed to load metrics: {e}")
            return
            
    # Leaderboard
    st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
    st.subheader("🏆 Performance Leaderboard")
    
    leaderboard_data = []
    for model_name, metrics in metrics_dict.items():
        leaderboard_data.append({
            "Model": model_name,
            "Accuracy": metrics["Accuracy"],
            "ROC-AUC": metrics["ROC-AUC"],
            "F1-Score": metrics["F1-Score"],
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"]
        })
        
    ldf = pd.DataFrame(leaderboard_data).sort_values(by="ROC-AUC", ascending=False)
    # Format for display
    display_ldf = ldf.copy()
    for col in ["Accuracy", "ROC-AUC", "F1-Score", "Precision", "Recall"]:
        display_ldf[col] = display_ldf[col].apply(lambda x: f"{x:.4f}")
        
    st.dataframe(display_ldf.set_index("Model"), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("ROC Curves Comparison")
        fig_roc = go.Figure()
        
        for model_name, metrics in metrics_dict.items():
            fpr, tpr, _ = metrics["ROC Curve"]
            auc = metrics["ROC-AUC"]
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'{model_name} (AUC={auc:.3f})'))
            
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), name='Random', showlegend=False))
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                              template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_roc, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Calibration Curves")
        fig_cal = go.Figure()
        
        for model_name, metrics in metrics_dict.items():
            prob_true, prob_pred = metrics["Calibration Curve"]
            fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode='lines+markers', name=model_name))
            
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), name='Perfectly calibrated', showlegend=False))
        fig_cal.update_layout(xaxis_title="Mean Predicted Probability", yaxis_title="Fraction of Positives",
                              template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_cal, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
