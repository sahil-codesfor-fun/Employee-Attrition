import streamlit as st
import os

def load_css():
    """Loads the custom CSS for the app."""
    css_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'style.css')
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    else:
        st.warning("Custom CSS file not found.")

def kpi_card(title, value, description=""):
    """
    Renders a custom styled KPI card.
    """
    st.markdown(f"""
    <div class="glass-card kpi-card animated-section">
        <div class="kpi-label">{title}</div>
        <div class="kpi-value">{value}</div>
        <div style="color: var(--text-muted); font-size: 0.9rem;">{description}</div>
    </div>
    """, unsafe_allow_html=True)

def section_header(title, subtitle=""):
    """
    Renders a section header with optional subtitle.
    """
    st.markdown(f"""
    <div class="animated-section" style="margin-top: 2rem; margin-bottom: 1.5rem;">
        <h2>{title}</h2>
        {f'<p style="color: var(--text-muted);">{subtitle}</p>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)

def animated_progress(label, value, max_value=100, color="var(--primary-color)"):
    """
    Renders a custom animated progress bar.
    """
    percentage = min(100, max(0, (value / max_value) * 100))
    st.markdown(f"""
    <div style="margin-bottom: 1rem;">
        <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
            <span style="color: var(--text-main); font-weight: 500;">{label}</span>
            <span style="color: var(--text-muted);">{percentage:.1f}%</span>
        </div>
        <div style="background-color: var(--bg-dark); border-radius: 8px; height: 10px; width: 100%; overflow: hidden;">
            <div style="background: linear-gradient(to right, var(--accent-color), {color}); width: {percentage}%; height: 100%; border-radius: 8px; transition: width 1.5s ease-in-out;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def show_tooltip(text, tooltip_content):
    """
    Renders text with a native tooltip using Streamlit help argument.
    (Wrapped for convenience)
    """
    st.markdown(f'<span title="{tooltip_content}" style="border-bottom: 1px dotted var(--accent-color); cursor: help;">{text}</span>', unsafe_allow_html=True)

