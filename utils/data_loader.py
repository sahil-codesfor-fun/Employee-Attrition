import os
import urllib.request
import pandas as pd
import streamlit as st

DATA_URL = 'https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv'
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'emp_attrition.csv')

@st.cache_data
def load_data():
    """
    Downloads the dataset if not present, and loads it into a Pandas DataFrame.
    """
    if not os.path.exists(DATA_PATH):
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        try:
            print(f"Downloading dataset from {DATA_URL}...")
            urllib.request.urlretrieve(DATA_URL, DATA_PATH)
            print("Download complete.")
        except Exception as e:
            st.error(f"Failed to download dataset: {e}")
            return None
    
    try:
        df = pd.read_csv(DATA_PATH)
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

def get_data_summary(df):
    """
    Returns basic summary statistics of the dataset.
    """
    return {
        "Total Employees": len(df),
        "Features": len(df.columns),
        "Attrition Count": len(df[df['Attrition'] == 'Yes']) if 'Attrition' in df.columns else 0,
        "Attrition Rate": f"{(len(df[df['Attrition'] == 'Yes']) / len(df) * 100):.2f}%" if 'Attrition' in df.columns else "0%"
    }
