import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk .stem.porter import PorterStemmer
ps = PorterStemmer()

def transform_Text(Text):
    Text =Text.lower()
    Text=nltk.word_tokenize(Text)
    y =[]
    for i in Text:
        if i.isalnum():
            y.append(i)
    Text =y[:]
    y.clear()
    for i in Text:
        if i not in stopwords.words('english') and i not in string.punctuation:
         y.append(i)
    Text =y[:]
    y.clear()
    for i in Text:
       y.append(ps.stem(i))

    return "  " .join(y)
tfidf = pickle.load(open('vectorizer.pkl','rb'))
Model = pickle.load(open('Model.pkl','rb'))

st.title("SMS/Email Spam Classifier")

input_sms = st.text_input("Enter the message")

if st.button("Predict"):

    # 1. Preprocess
    transformed_sms = transform_Text(input_sms)

    # 2. Vectorize
    vector_input = tfidf.transform([transformed_sms])

    # 3. Predict
    result = Model.predict(vector_input)[0]

    # 4. Display
    if result == 1:
        st.error("Spam")
    else:
        st.success("Not Spam")


