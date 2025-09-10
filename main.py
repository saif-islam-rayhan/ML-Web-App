from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np

# Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Create FastAPI app
app = FastAPI(title="Iris Classification API")

# Define input data model
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.post("/predict")
async def predict(features: IrisFeatures):
    # Convert features to numpy array
    input_data = np.array([[features.sepal_length, features.sepal_width, 
                           features.petal_length, features.petal_width]])
    
    # Make prediction
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)[0]
    
    # Map prediction to class name
    class_names = iris.target_names
    predicted_class = class_names[prediction[0]]
    
    return {
        "prediction": predicted_class,
        "probabilities": probabilities.tolist()
    }

@app.get("/")
async def root():
    return {"message": "Iris Classification API is running!"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)