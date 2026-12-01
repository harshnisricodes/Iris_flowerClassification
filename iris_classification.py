
import pandas as pd

# Load the Iris dataset
data = pd.read_csv("dataset/Iris.csv")

# Display first five records
print("First 5 Records:")
print(data.head())

# Display dataset shape
print("\nDataset Shape:")
print(data.shape)

# Display dataset information
print("\nDataset Information:")
data.info()

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Count each flower species
print("\nSpecies Count:")
print(data["Species"].value_counts())


import matplotlib.pyplot as plt
import seaborn as sns

# Remove the ID column
data = data.drop("Id", axis=1)

# 1. Species distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=data, x="Species")
plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# 2. Sepal length comparison
plt.figure(figsize=(7, 5))
sns.boxplot(data=data, x="Species", y="SepalLengthCm")
plt.title("Sepal Length Comparison")
plt.tight_layout()
plt.show()

# 3. Petal length comparison
plt.figure(figsize=(7, 5))
sns.boxplot(data=data, x="Species", y="PetalLengthCm")
plt.title("Petal Length Comparison")
plt.tight_layout()
plt.show()

# 4. Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    data.drop("Species", axis=1).corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()


from sklearn.model_selection import train_test_split

# Separate input and output
X = data.drop("Species", axis=1)
y = data["Species"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


from sklearn.tree import DecisionTreeClassifier

# Create the Decision Tree model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")


# Predict flower species using testing data
y_pred = model.predict(X_test)

print("\nActual Species:")
print(y_test.values)

print("\nPredicted Species:")
print(y_pred)


from sklearn.metrics import accuracy_score

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")


from sklearn.metrics import confusion_matrix, classification_report

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

print("\nConfusion Matrix:")
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.show()

# Generate classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Predict a flower using custom measurements

print("\n--- Iris Flower Prediction ---")

sepal_length = float(input("Enter sepal length: "))
sepal_width = float(input("Enter sepal width: "))
petal_length = float(input("Enter petal length: "))
petal_width = float(input("Enter petal width: "))

flower = pd.DataFrame([{
    "SepalLengthCm": sepal_length,
    "SepalWidthCm": sepal_width,
    "PetalLengthCm": petal_length,
    "PetalWidthCm": petal_width
}])

prediction = model.predict(flower)

prediction = model.predict(flower)

print("\nPredicted Flower Species:", prediction[0])
