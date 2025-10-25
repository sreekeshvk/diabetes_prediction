import streamlit as st
import pickle
from PIL import Image


st.sidebar.title("Other prediction models")
st.sidebar.info("This is your app sidebar.")

def diebetes():
    st.title("Dibetes prediction")
    img = Image.open("diabetes.jpg")
    st.image(img,width=500)
    Pregnancies = st.text_input("Pregnancies")
    Glucose = st.text_input("Glucose")
    BP = st.text_input("Blood preasure")
    SkinThickness = st.text_input("Skin Thickness")
    Insulin = st.text_input("Insulin")
    BMI = st.text_input("BMI")
    DiabetesPedigreeFunction = st.text_input("Diabetes Pedigree Function")
    Age = st.text_input("Age")
    features = [Pregnancies,Glucose,BP,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age]

    scaler = pickle.load(open('scaler.sav','rb'))
    model = pickle.load(open('model.sav','rb'))

    pred = st.button('predict')
    if pred:
        result  = model.predict(scaler.transform([features]))
        if result == 0:
            st.write("you may not have diabetes")
        else:
            st.write("you may have diabetes")
diebetes()

