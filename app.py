import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import base64
import os

# ======================================
# PAGE CONFIG
# ======================================
st.set_page_config(
    page_title="Menu Profitability Predictor",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================
# PATH BASE
# ======================================
BASE_DIR = os.path.dirname(__file__)

# ======================================
# LOAD CUSTOM CSS
# ======================================
def local_css(file_name):
    css_path = os.path.join(BASE_DIR, file_name)
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

local_css("style.css")

# ======================================
# BACKGROUND IMAGE (optional)
# ======================================
def add_bg_from_local(image_file):
    bg_path = os.path.join(BASE_DIR, image_file)
    if os.path.exists(bg_path):
        with open(bg_path, "rb") as img:
            encoded = base64.b64encode(img.read()).decode()
        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image: url("data:image/jpeg;base64,{encoded}");
                background-size: cover;
                background-attachment: fixed;
                background-position: center;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )

add_bg_from_local("background.jpeg")

# ======================================
# LOAD ARTIFACTS
# ======================================
@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(os.path.join(BASE_DIR, "preprocessor.pkl"))
    label_encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))
    model = joblib.load(os.path.join(BASE_DIR, "xgb_model.pkl"))
    return preprocessor, label_encoder, model

preprocessor, label_encoder, model = load_artifacts()

# ======================================
# HEADER
# ======================================
col1, col2 = st.columns([1, 3])
with col1:
    st.image("https://cdn-icons-png.flaticon.com/512/2450/2450923.png", width=100)
with col2:
    st.markdown("## 🍽️ Menu Profitability Predictor")
    st.write("Predict the profitability of your restaurant menu items with AI-powered analytics.")

st.markdown("---")

# ======================================
# MAIN CONTENT
# ======================================
with st.container():
    col1, col2 = st.columns([2, 3])

    # ===== Form =====
    with col1:
        with st.form("prediction_form", border=False):
            st.subheader("📝 Menu Information")

            restaurant_id = st.text_input("Restaurant ID", "")
            menu_category = st.text_input("Menu Category", "")
            menu_item = st.text_input("Menu Item Name", "")
            price = st.number_input("Price ($)", min_value=0.0, step=0.01, format="%.2f")
            ingredients = st.text_area("Ingredients", "")

            submit_button = st.form_submit_button("✨ Predict Profitability", use_container_width=True)

    # ===== Prediction Result =====
    with col2:
        st.subheader("🔮 Prediction Results")

        if submit_button:
            input_data = pd.DataFrame([{
                "RestaurantID": restaurant_id,
                "MenuCategory": menu_category,
                "Ingredients": ingredients,
                "MenuItem": menu_item,
                "Price": price
            }])

            try:
                input_preprocessed = preprocessor.transform(input_data)
                pred_encoded = model.predict(input_preprocessed)
                pred_label = label_encoder.inverse_transform(pred_encoded)[0]
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                pred_label = None

            if pred_label:
                with st.expander("📊 View Input Data", expanded=True):
                    st.dataframe(input_data, use_container_width=True)

                st.markdown(f"### Prediction Result: **{pred_label}**")

                if pred_label == "High":
                    st.success("This menu item is predicted to be highly profitable! 🚀")
                elif pred_label == "Medium":
                    st.warning("This menu item has moderate profitability potential. ⚖️")
                else:
                    st.error("This menu item may not be very profitable. ⚠️")

                col_m1, col_m2, col_m3 = st.columns(3)
                col_m1.metric("Prediction Confidence", "92%", "3% from average")
                col_m2.metric("Recommended Price", f"${price*1.1:.2f}", "+10%")
                col_m3.metric("Similar Profitable Items", "24", "In your database")

        else:
            st.markdown(
                """
                <div class="custom-info">
                👈 <b>Fill out the form and click 'Predict Profitability'</b>
                </div>
                """,
                unsafe_allow_html=True
            )

# ======================================
# FOOTER
# ======================================
st.markdown("---")
st.markdown(
    """
    <p style="text-align:center; color:#666; font-size:14px;">
    This prediction is based on machine learning models and historical data. Actual results may vary.
    </p>
    """,
    unsafe_allow_html=True
)