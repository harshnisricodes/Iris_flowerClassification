# Iris Flower Classification 🌸

## Project Overview
This project focuses on classifying Iris flowers into three species using Machine Learning with Python. A Decision Tree Classifier is trained using flower measurements to predict the species accurately.

## Objective
To build a Machine Learning model that predicts the species of an Iris flower based on its sepal and petal measurements.

## Dataset
The project uses the Iris dataset (`Iris.csv`), which contains 150 flower samples belonging to three species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

Each sample contains four features:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow
1. Imported the required Python libraries.
2. Loaded and explored the Iris dataset.
3. Checked for missing values and analyzed species distribution.
4. Performed Exploratory Data Analysis (EDA) using visualizations.
5. Split the dataset into training and testing sets.
6. Trained a Decision Tree Classifier.
7. Evaluated the model using accuracy and classification metrics.
8. Implemented interactive prediction using custom flower measurements.

## Model Performance

**Algorithm:** Decision Tree Classifier

**Accuracy:** 93.33%

The model was evaluated using a test dataset containing 30 samples.

## Sample Prediction

**Input:**
- Sepal Length: 5.1
- Sepal Width: 3.5
- Petal Length: 1.4
- Petal Width: 0.2

**Predicted Species:** Iris-setosa

## How to Run the Project

1. Clone this repository:

   ```bash
   git clone YOUR_REPOSITORY_URL
   ```

2. Navigate to the project folder:

   ```bash
   cd CodeAlpha_IrisFlowerClassification
   ```

3. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

4. Run the Python file:

   ```bash
   python iris_classification.py
   ```

5. Enter the flower measurements when prompted to get the predicted species.

## Project Structure

```text
CodeAlpha_IrisFlowerClassification/
│
├── dataset/
│   └── Iris.csv
│
├── iris_classification.py
│
└── README.md
```

## Author
Harshni Sri
