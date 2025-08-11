import joblib
import numpy as np

model = joblib.load("ai_model.pkl")

age = float(input("Enter the Age: "))
gender = float(input("Enter the Gender : "))
bt = float(input("Enter the BodyType : "))     
hei = float(input("Enter the Height : "))



res = model.predict(np.array([[age, gender, bt, hei]]))
print("Weight is: ",res)