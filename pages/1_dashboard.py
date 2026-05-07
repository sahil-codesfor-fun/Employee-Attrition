import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from utils.data_loader import load_data, get_data_summary
from utils.ui_components import load_css, kpi_card, section_header
import time

st.set_page_config(page_title="Dashboard | HR Analytics", layout="wide")
load_css()

def main():
    st.markdown('<div class="animated-section"><h1>📊 Executive Dashboard</h1></div>', unsafe_allow_html=True)
    
    with st.spinner("Loading HR Data..."):
        df = load_data()
        time.sleep(0.5) # for smooth loading animation
        
    if df is None:
        st.error("Data could not be loaded. Please check the connection.")
        return
        
    summary = get_data_summary(df)
    
    # KPIs
    st.markdown('<div class="animated-section">', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        kpi_card("Total Employees", summary["Total Employees"])
    with col2:
        kpi_card("Attrition Count", summary["Attrition Count"])
    with col3:
        kpi_card("Attrition Rate", summary["Attrition Rate"])
    with col4:
        avg_age = f"{df['Age'].mean():.1f} yrs"
        kpi_card("Avg Employee Age", avg_age)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Department-wise Attrition")
        fig = px.histogram(df, x="Department", color="Attrition", barmode="group",
                           color_discrete_sequence=['var(--primary-color)', 'var(--accent-color)'],
                           template="plotly_dark")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Age Distribution by Attrition")
        fig = px.box(df, x="Attrition", y="Age", color="Attrition",
                     color_discrete_sequence=['var(--primary-color)', 'var(--accent-color)'],
                     template="plotly_dark")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Job Satisfaction vs Attrition")
        sat_df = df.groupby(['JobSatisfaction', 'Attrition']).size().reset_index(name='Count')
        fig = px.bar(sat_df, x="JobSatisfaction", y="Count", color="Attrition", barmode="stack",
                     color_discrete_sequence=['var(--primary-color)', 'var(--accent-color)'],
                     template="plotly_dark")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col4:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Monthly Income Trends")
        fig = px.histogram(df, x="MonthlyIncome", color="Attrition", marginal="box",
                           color_discrete_sequence=['var(--primary-color)', 'var(--accent-color)'],
                           template="plotly_dark")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
