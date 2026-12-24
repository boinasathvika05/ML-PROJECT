import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.linear_model import LinearRegression
df=pd.read_csv("house_data (1).csv")
x=df[['Area','Bedroom','Bathroom','Floors','Age_Years','Parking']]
y=df.Price
model=LinearRegression()
model.fit(x,y)
app=FastAPI()
class HouseData(BaseModel):
    Area:float
    Bedroom:int
    Bathroom:int
    Floors:int
    Age_Years:int
    Parking:int
@app.post("/predict")
def predict_price(data:HouseData):
    house=[[
        data.Area,
        data.Bedroom,
        data.Bathroom,
        data.Floors,
        data.Age_Years,
        data.Parking
    ]]
    pred=model.predict(house)
    return{
    "predicted_price":pred[0]
    }