import streamlit as st
from predictor import predict_career

st.set_page_config(page_title="AI Career Counsellor")

st.title("🎓 AI Virtual Career Counsellor (ML Powered)")

user_input = st.text_input("Tell me about your interests:")

if st.button("Get Career Suggestions"):
    if user_input:
        category, careers = predict_career(user_input)

        st.subheader(f"Detected Interest: {category.upper()}")

        st.write("Recommended Career Paths:")
        for career in careers:
            st.success(career)
    else:
        st.warning("Please enter your interests.")