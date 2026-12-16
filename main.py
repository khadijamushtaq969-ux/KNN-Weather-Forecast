import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv('weather_forecast_data.csv')
df.info()
df.head(3)
x = df[['Temperature', 'Humidity', 'Wind_Speed', 'Cloud_Cover', 'Pressure']]
y = df['Rain']

# Step 2: split into training and testing
x_train, x_test, y_train, y_test = train_test_split(
    x,y,
    test_size=0.2,
    random_state=42
)

# step 3: Scale feature
scaler_linear= StandardScaler()
x_train_scaled= scaler_linear.fit_transform(x_train)
x_test_scaled= scaler_linear.transform(x_test)

# Step 4: Find best K and distance

k_values = range(1, 21)

distances = ['euclidean', 'manhattan', 'minkowski', 'chebyshev']

best_accuracy = 0

for distance in distances:
    for k in k_values:

        knn_model = KNeighborsClassifier(
            n_neighbors=k,
            metric=distance
        )

        knn_model.fit(x_train_scaled, y_train)

        y_pred = knn_model.predict(x_test_scaled)

        accuracy = accuracy_score(y_test, y_pred)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_k = k
            best_distance = distance

# Step 5: Display best K and distance

print("Best K:", best_k)
print("Best Distance:", best_distance)
print("Highest Accuracy:", best_accuracy)
print("Accuracy Percentage:", best_accuracy * 100, "%")

# Step 6: Plot KNN Accuracy Graph

distances = ['euclidean', 'manhattan', 'minkowski', 'chebyshev']
k_values = range(1, 21)

plt.figure(figsize=(10, 6))

for distance in distances:
    accuracies = []

    for k in k_values:
        knn_model = KNeighborsClassifier(
            n_neighbors=k,
            metric=distance
        )

        knn_model.fit(x_train_scaled, y_train)
        y_pred = knn_model.predict(x_test_scaled)

        accuracies.append(accuracy_score(y_test, y_pred) * 100)

    plt.plot(k_values, accuracies, marker='o', label=distance)

plt.xlabel('K Values')
plt.ylabel('Accuracy (%)')
plt.title('KNN Accuracy for Different K Values and Distances')
plt.legend()
plt.grid()
plt.show()

