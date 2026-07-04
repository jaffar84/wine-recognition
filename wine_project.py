# Import the Wine Recognition dataset
from sklearn.datasets import load_wine

# Load the dataset as a Pandas DataFrame
wine = load_wine(as_frame=True)

# Store the dataset
df = wine.frame

"""
Inspecting the dataset by displaying the first five observations,
the dataset information, and descriptive statistics.
"""

# Display the first five observations
print(df.head())

# Display dataset information
print(df.info())

# Display summary statistics
print(df.describe())

# Display all variables in the dataset
print(df.columns)

"""
Examining the target variable by counting the number of observations
in each class.
"""

# Display the number of observations in each target class
print(df["target"].value_counts())

"""
Data visualization
"""

import matplotlib.pyplot as plt

# Create the scatter plot
plt.figure(figsize=(8, 6))

plt.scatter(
    df["alcohol"],
    df["color_intensity"],
    c=df["target"],
    cmap="viridis"
)
plt.title("Wine Cultivars")
plt.xlabel("Alcohol")
plt.ylabel("Color Intensity")

plt.colorbar(label="Wine Class")

plt.show()

"""
Preparing the classification dataset
"""

# Predictor variables
X = df.drop("target", axis=1)

# Target variable
y = df["target"]

"""
Splitting the dataset into training and testing sets
"""

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

"""
Classification model
"""

from sklearn.linear_model import LogisticRegression

# Create the classification model
classification_model = LogisticRegression(max_iter=5000)

# Train the model
classification_model.fit(X_train, y_train)

# Predict the wine cultivars
y_pred = classification_model.predict(X_test)

"""
Calculating the model accuracy which represents the proportion 
of correctly classified wine samples.
"""

from sklearn.metrics import accuracy_score

# Calculate the classification accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"Classification Accuracy: {accuracy:.4f}")


"""
The confusion matrix
"""

from sklearn.metrics import confusion_matrix

# Generate the confusion matrix
cm = confusion_matrix(y_test, y_pred)

print(cm)

"""
Plotting the confusion matrix
"""

plt.figure(figsize=(6, 5))

plt.imshow(cm, cmap="Blues")

plt.title("Wine Classification Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.colorbar()

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.show()





"""
An alternative approach
Regression
"""

# Predictor variables
X_reg = df.drop(["alcohol", "target"], axis=1)

# Target variable
y_reg = df["alcohol"]

"""
The regression dataset is then divided into training and testing subsets
"""
from sklearn.model_selection import train_test_split

# Split the regression dataset
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

"""
A Linear Regression model is then created and trained using the training data
"""

from sklearn.linear_model import LinearRegression

# Create the regression model
regression_model = LinearRegression()

# Train the model
regression_model.fit(X_train_reg, y_train_reg)

# Predict alcohol content
y_reg_pred = regression_model.predict(X_test_reg)

"""
Model evaluation by MSE
"""


from sklearn.metrics import mean_squared_error

# Calculate the Mean Squared Error
mse = mean_squared_error(y_test_reg, y_reg_pred)

print(f"Mean Squared Error (MSE): {mse:.4f}")

"""
Visualizing
"""

plt.figure(figsize=(7,6))

plt.scatter(
    y_test_reg,
    y_reg_pred
)

plt.plot(
    [y_test_reg.min(), y_test_reg.max()],
    [y_test_reg.min(), y_test_reg.max()],
    color="red",
    linewidth=2
)

plt.title("Actual vs Predicted Alcohol Content")
plt.xlabel("Actual Alcohol Content")
plt.ylabel("Predicted Alcohol Content")

plt.grid(True)

plt.show()
