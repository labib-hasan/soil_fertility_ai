import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("../dataset/soil_data.csv")

# Clean data
data.fillna(data.mean(numeric_only=True), inplace=True)

# Encode labels
encoder = LabelEncoder()
data["Fertility"] = encoder.fit_transform(data["Fertility"])

# Split features and target
X = data.drop("Fertility", axis=1).values
y = data["Fertility"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=0
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

print(f"Model Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

# Function to get user input and predict
def predict_fertility():
    print("\nEnter soil parameters to predict fertility:")
    try:
        ph = float(input("pH: "))
        n = float(input("N (Nitrogen): "))
        p = float(input("P (Phosphorus): "))
        k = float(input("K (Potassium): "))
        oc = float(input("OC (Organic Carbon): "))
        moisture = float(input("Moisture: "))
        ec = float(input("EC (Electrical Conductivity): "))
        temperature = float(input("Temperature: "))

        # Create input array
        user_input = [[ph, n, p, k, oc, moisture, ec, temperature]]

        # Scale the input
        user_input_scaled = scaler.transform(user_input)

        # Predict
        prediction = model.predict(user_input_scaled)
        fertility_label = encoder.inverse_transform(prediction)[0]

        print(f"\nPredicted Soil Fertility: {fertility_label}")
        print(f"Model Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

    except ValueError:
        print("Invalid input. Please enter numeric values.")

# Run prediction
predict_fertility()
