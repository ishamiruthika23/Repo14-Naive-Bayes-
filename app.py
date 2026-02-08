import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("naive_bayes_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.set_page_config(page_title="Spam Detection App", layout="centered")

st.title("📩 Spam Message Detection")
st.write("Enter a message to check whether it is Spam or Ham")

user_input = st.text_area("Enter your message")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message")
    else:
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)

        if prediction[0] == 1:
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is HAM (Not Spam)")