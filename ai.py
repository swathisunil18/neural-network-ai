import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib

mydata=pd.read_csv("persons.csv")
print(mydata)

ge_le = LabelEncoder()
mydata["Gender_enc"] = ge_le.fit_transform(mydata[["Gender"]])

bt_le = LabelEncoder()
mydata["BodyType_enc"] =bt_le.fit_transform(mydata[["BodyType"]])

x = mydata[["Age","Gender_enc","BodyType_enc","Height"]]
y = mydata["Weight"]


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)


model= Sequential()
model.add(Dense(5,activation="relu",input_shape=(4,)))
#5 is the no of neurons
#4 is the feature nos
model.add(Dense(5,activation="relu"))
model.add(Dense(5,activation="relu"))
model.add(Dense(1))

model.compile(optimizer="adam",loss="mse")
model.fit(x_train,y_train,epochs=100)
#epochs is no of repetition,here it is 100


joblib.dump(model, "ai_model.pkl")
print("Model trained and saved as ai_model.pkl")
