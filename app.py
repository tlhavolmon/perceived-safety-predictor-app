import base64
import os
import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# 1. PAGE CONFIG & PATHS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Perceived Feeling of Safety Predictor",
    page_icon="🛡️",
    layout="wide",
)

MODEL_PATH = "rf_model.pkl"
BG_IMAGE_PATH = "background.jpg"


# ---------------------------------------------------------
# 2. BACKGROUND IMAGE & ENHANCED VISIBILITY STYLING
# ---------------------------------------------------------
def apply_enhanced_background(image_path: str):
  if not os.path.exists(image_path):
    st.warning(f"Background image '{image_path}' not found.")
    return

  with open(image_path, "rb") as img_file:
    encoded_string = base64.b64encode(img_file.read()).decode()

  st.markdown(
      f"""
        <style>
        .stApp {{
            background-image: linear-gradient(
                rgba(255, 255, 255, 0.35), 
                rgba(255, 255, 255, 0.35)
            ), url("data:image/jpeg;base64,{encoded_string}");
            background-size: cover;
            background-position: center center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        [data-testid="stForm"], .prediction-card, .header-card {{
            background: rgba(255, 255, 255, 0.86) !important;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-radius: 14px;
            padding: 24px;
            border: 1px solid rgba(200, 210, 220, 0.8);
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }}
        h1, h2, h3, label, .stMarkdown p {{
            color: #0f172a !important;
            font-weight: 600;
        }}
        </style>
        """,
      unsafe_allow_html=True,
  )


apply_enhanced_background(BG_IMAGE_PATH)


# ---------------------------------------------------------
# 3. LOAD PRE-TRAINED MODEL BUNDLE (CACHED)
# ---------------------------------------------------------
@st.cache_resource
def load_model_bundle(model_path: str):
  return joblib.load(model_path)


bundle = load_model_bundle(MODEL_PATH)
rf_model = bundle["model"]
features = bundle["features"]
cat_cols = bundle["cat_cols"]
encoded_columns = bundle["encoded_columns"]
feature_meta = bundle["feature_meta"]
target_labels = bundle["target_labels"]

# ---------------------------------------------------------
# 4. HUMAN-READABLE LABELS FOR UI
# ---------------------------------------------------------
FRIENDLY_LABELS = {
    "age": "Age (Years)",
    "TOTNOPHH": "Total Number of People in Household",
    "K_MOTORIS": "Household Motorised Vehicle Ownership",
    "Q21topiccrime": "Main Crime Topic / Concern",
    "Q321Home": "Protection Measure: Home Security",
    "Q323Weapons": "Protection Measure: Weapons",
    "Q324PrivSecur": "Protection Measure: Private Security",
    "Q325SelfHelp": "Protection Measure: Self-Help / Community Group",
    "Q326Other": "Protection Measure: Other",
    "Female": "Female",
    "Black_African": "Population Group: Black African",
    "Coloured": "Population Group: Coloured",
    "White": "Population Group: White",
    "PropertyCimes_People_from_this_area": (
        "Property Crimes: Perpetrated by People from This Area"
    ),
    "PropertyCimes_People_from_other_areas_in_South_Africa": (
        "Property Crimes: Perpetrated by People from Other Areas in SA"
    ),
    "ViolentCrimes_People_from_this_area": (
        "Violent Crimes: Perpetrated by People from This Area"
    ),
    "ViolentCimes_People_from_other_areas_in_South_Africa": (
        "Violent Crimes: Perpetrated by People from Other Areas in SA"
    ),
    "CrimeCause_Drugs_related_need": "Perceived Crime Cause: Drug-Related Need",
    "CrimeCause_Real_need_Food_Clothes_Accomodation": (
        "Perceived Crime Cause: Real Need (Food, Clothes, Accommodation)"
    ),
    "VehiclePhysicalProtection": "Vehicle Physical Protection Measures",
}

# ---------------------------------------------------------
# 5. APP HEADER & USER INPUT FORM
# ---------------------------------------------------------
st.markdown(
    """
    <div class="header-card">
        <h1 style="margin-bottom: 4px;">🛡️ Perceived Feeling of Safety Predictor</h1>
        <p style="margin-bottom: 0; color: #334155;">
            Enter respondent characteristics below to predict <b>Perceived Feeling of Safety (Q33FeelSafer)</b> 
            using a Random Under-Sampled (RUS) & Tuned Random Forest model.
        </p>
    </div>
    <br>
    """,
    unsafe_allow_html=True,
)

with st.form("prediction_form"):
  st.subheader("Respondent Characteristics & Crime Perceptions")
  user_inputs = {}

  cols = st.columns(3)
  for idx, feat in enumerate(features):
    col_container = cols[idx % 3]
    label = FRIENDLY_LABELS.get(feat, feat)
    meta = feature_meta[feat]

    with col_container:
      if meta["type"] == "categorical":
        user_inputs[feat] = st.selectbox(
            label=label, options=meta["options"], key=feat
        )
      else:
        user_inputs[feat] = st.number_input(
            label=label,
            min_value=meta["min"],
            max_value=meta["max"],
            value=meta["median"],
            step=1.0,
            key=feat,
        )

  st.markdown("<br>", unsafe_allow_html=True)
  submitted = st.form_submit_button(
      "Predict Perceived Safety", use_container_width=True, type="primary"
  )

# ---------------------------------------------------------
# 6. PREDICTION & PROBABILITY DISPLAY
# ---------------------------------------------------------
if submitted:
  input_df = pd.DataFrame([user_inputs])
  input_encoded = pd.get_dummies(
      input_df, columns=cat_cols, drop_first=True, dtype=int
  )
  input_aligned = input_encoded.reindex(columns=encoded_columns, fill_value=0)

  pred_code = int(rf_model.predict(input_aligned)[0])
  pred_probs = rf_model.predict_proba(input_aligned)[0]
  pred_label = target_labels.get(pred_code, f"Class {pred_code}")

  st.markdown("<br>", unsafe_allow_html=True)
  st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
  st.subheader("📊 Prediction Result")

  res_col1, res_col2 = st.columns([1, 2])
  with res_col1:
    if pred_code == 1:
      st.success(f"### Predicted Outcome:\n**{pred_label}**")
    else:
      st.warning(f"### Predicted Outcome:\n**{pred_label}**")

  with res_col2:
    st.write("**Class Probabilities:**")
    for class_idx, prob in enumerate(pred_probs):
      class_name = target_labels.get(class_idx, f"Class {class_idx}")
      st.write(f"{class_name}: **{prob * 100:.1f}%**")
      st.progress(float(prob))

  st.markdown("</div>", unsafe_allow_html=True)
