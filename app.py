import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("Sentiment Analysis App")
st.write("Enter a sentence and check if it is Positive or Negative")

user_input = st.text_area("Enter Text Here:")

if st.button("Predict"):
    if user_input.strip() != "":
        transformed_text = vectorizer.transform([user_input])
        prediction = model.predict(transformed_text)

        if prediction[0] == 1:
            st.success("Positive Sentiment 😊")
        else:
            st.error("Negative Sentiment 😞")
    else:
        st.warning("Please enter some text.")
