import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Example: load your dataset
data = pd.read_csv("upload.csv")


# Split features and labels
X = data.drop("target", axis=1)   # replace "target" with your actual label column
y = data["target"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model (overwrites old result_random.pkl)
with open("result_random.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model retrained and saved as result_random.pkl")
