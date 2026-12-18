import streamlit as st
import pandas as pd
import sys
from src.logger import log_prediction
from pathlib import Path
from datetime import datetime, time
from zoneinfo import ZoneInfo

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_complaint, classification_model


##Configure the Page
st.set_page_config(
    page_title="CivicResolve AI",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

##Extract Dropdown Values

preprocessor = classification_model.named_steps["preprocessor"]

categorical_pipeline = preprocessor.named_transformers_["categorical"]

encoder = categorical_pipeline.named_steps["encoder"]

categorical_cols = categorical_pipeline.named_steps["imputer"].feature_names_in_

category_options = {
    col: sorted(encoder.categories_[i].tolist())
    for i, col in enumerate(categorical_cols)
}
#Create the Application Header
header, region = st.columns([4, 1])

with header:
    st.title("CivicResolve AI")
    st.caption("MUNICIPAL COMPLAINT INTELLIGENCE SYSTEM")

with region:
    st.badge("Manhattan · NYC", color="blue")
    st.badge("Machine Learning", color="green")

st.subheader("Understand complaints. Anticipate delays.")

st.write(
    "Estimate municipal complaint resolution time and "
    "identify potential delays using machine learning."
)

st.divider()

#Create the Main Layout

input_col, output_col = st.columns(
    [1.7, 1],
    gap="large"
)

#Build the Complaint Input Form

with input_col:

    st.header("Complaint Details")

    with st.form("complaint_form"):

        with st.container(border=True):

            st.subheader("01 · Complaint Information")

            col1, col2 = st.columns(2)

            with col1:
                agency = st.selectbox(
                    "Responsible Agency",
                    category_options["agency"],
                    index=None
                )

            with col2:
                complaint_type = st.selectbox(
                    "Complaint Type",
                    category_options["complaint_type"],
                    index=None
                )

            complaint_detail = st.selectbox(
                "Complaint Detail",
                category_options["complaint_detail"],
                index=None
            )

            additional_details = st.selectbox(
                "Additional Details",
                category_options["additional_details"],
                index=None
            )

        with st.container(border=True):

            st.subheader("02 · Location Information")

            col1, col2 = st.columns(2)

            with col1:
                incident_zip = st.selectbox(
                    "ZIP Code",
                    category_options["incident_zip"],
                    index=None
                )

                community_board = st.selectbox(
                    "Community Board",
                    category_options["community_board"],
                    index=None
                )

                location_type = st.selectbox(
                    "Location Type",
                    category_options["location_type"],
                    index=None
                )

            with col2:
                council_district = st.selectbox(
                    "Council District",
                    category_options["council_district"],
                    index=None
                )

                police_precinct = st.selectbox(
                    "Police Precinct",
                    category_options["police_precinct"],
                    index=None
                )

                address_type = st.selectbox(
                    "Address Type",
                    category_options["address_type"],
                    index=None
                )

            with st.expander("Geographical Coordinates (Optional)"):

                col1, col2 = st.columns(2)

                with col1:
                    latitude = st.number_input(
                        "Latitude",
                        min_value=-90.0,
                        max_value=90.0,
                        value=None,
                        format="%.6f"
                    )

                with col2:
                    longitude = st.number_input(
                        "Longitude",
                        min_value=-180.0,
                        max_value=180.0,
                        value=None,
                        format="%.6f"
                    )

        with st.container(border=True):

            st.subheader("03 · Registration Details")

            col1, col2 = st.columns(2)

            with col1:
                created_date = st.date_input(
                    "Registration Date",
                    value=datetime.now(
                        ZoneInfo("America/New_York")
                    ).date()
                )

            with col2:
                created_time = st.time_input(
                    "Registration Time",
                    value=time(9, 0)
                )

            open_data_channel_type = st.selectbox(
                "Reporting Channel",
                category_options["open_data_channel_type"],
                index=None
            )

            st.caption("Registration time must be in New York local time.")

        submitted = st.form_submit_button(
            "Analyze Complaint",
            type="primary",
            width="stretch"
        )



##Connect the Prediction Pipeline

if submitted:

    if agency is None or complaint_type is None:

        st.session_state.pop("prediction", None)

        st.error(
            "Please select the responsible agency and complaint type."
        )

    else:

        user_input = {
            "created_date": datetime.combine(
                created_date, created_time
            ),
            "agency": agency,
            "complaint_type": complaint_type,
            "complaint_detail": complaint_detail,
            "additional_details": additional_details,
            "location_type": location_type,
            "incident_zip": incident_zip,
            "address_type": address_type,
            "community_board": community_board,
            "council_district": council_district,
            "police_precinct": police_precinct,
            "open_data_channel_type": open_data_channel_type,
            "latitude": latitude,
            "longitude": longitude
        }

        user_input = {
            key: None if isinstance(value, str) and value == "UNKNOWN"
            else value
            for key, value in user_input.items()
        }

        try:

            with st.spinner("Analyzing complaint..."):

                result = predict_complaint(user_input)

                st.session_state["prediction"] = result

                try:
                    log_prediction(user_input, result)
                except OSError:
                    st.warning(
                            "Prediction generated, but logging failed."
        )

        except Exception as e:

            st.session_state.pop("prediction", None)

            st.error(f"Prediction failed: {e}")

##Build the Prediction Overview

with output_col:

    st.header("Prediction Overview")

    result = st.session_state.get("prediction")

    with st.container(border=True):

        st.caption("ESTIMATED RESOLUTION TIME")

        if result:

            st.metric(
                "Estimated Days",
                f"{result['resolution_days']:.2f} Days",
                label_visibility="collapsed"
            )

            st.write(
                f"Approximately {result['resolution_hours']:.2f} hours"
            )

        else:

            st.metric(
                "Estimated Days",
                "—",
                label_visibility="collapsed"
            )

            st.caption("Awaiting complaint details")

        st.divider()

        st.caption("Random Forest Regressor")

    with st.container(border=True):

        st.caption("DELAY ASSESSMENT")

        if result:

            if result["delay_prediction"] == 1:

                st.warning("Predicted to exceed 7 days")

            else:

                st.success("Predicted within 7 days")

        else:

            st.info("No prediction generated yet")

        st.divider()

        st.caption("Weighted SVM Classifier")

    with st.container(border=True):

        st.subheader("Model Information")

        st.write("**Resolution Time:** Random Forest")
        st.write("**Delay Detection:** Weighted SVM")
        st.write("**Delay Threshold:** 7 Days")
        st.write("**Training Data:** NYC 311 — Manhattan, 2025")

        st.caption(
            "Predictions are estimates, not guaranteed resolution deadlines."
        )


##Create the Footer

st.divider()

footer1, footer2 = st.columns([3, 1])

with footer1:

    st.caption(
        "CivicResolve AI · Machine Learning for Smarter Cities"
    )

with footer2:

    st.caption("Version 1.0")


