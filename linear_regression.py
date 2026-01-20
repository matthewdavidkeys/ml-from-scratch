import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import pandas as pd

class LinearRegression:
    def __init__(self, max_iter: int = 1000, learning_rate: float = 0.01) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        pass

    def predict(self, X: np.array):
        prediction = np.dot(X, self.weights) + self.b
        return prediction

    def update_weights(self):
        y_pred = self.predict(self.X)

        # #calculate loss
        # loss = 1/self.num_points * np.sum((self.y - y_pred) ** 2)
        # print(loss)

        error = y_pred - self.y

        dw = 2 / self.num_points * self.X.T @ error
        db = 2 / self.num_points * np.sum(error)

        self.weights = self.weights - self.learning_rate * dw
        self.b = self.b - self.learning_rate * db


    def fit(self, X: np.array, y) -> None:
        self.X = X
        self.y = y

        self.num_points, self.num_features = X.shape

        self.weights = np.ones(self.num_features)

        self.b = 0

        for i in range(self.max_iter):
            self.update_weights()

def main():
    X, y = load_diabetes(return_X_y=True)

    X = np.array(X)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

    regressor = LinearRegression(max_iter=20000, learning_rate=0.1)

    regressor.fit(X_train, y_train)

    y_pred = regressor.predict(X_test)

    result = pd.DataFrame({"actuals": y_test, "predictions": y_pred})
    print(result)

    print(f"MSE: {mean_squared_error(y_test, y_pred)}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred)}")
    print(f"R2: {r2_score(y_test, y_pred)}")

    plt.scatter(y_test, y_pred, color="orange")
    plt.show()


if __name__ == "__main__":
    main()