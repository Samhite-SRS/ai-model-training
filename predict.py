import math
from pathlib import Path

import joblib
import pandas as pd


def read_measurement(label):
    while True:
        try:
            value = float(input(f"{label} (cm): "))
            if math.isfinite(value) and value > 0:
                return value
        except ValueError:
            pass
        print("Enter a positive number, such as 5.1.")


def main():
    model = joblib.load(Path(__file__).with_name("model.pkl"))
    flower = pd.DataFrame([{
        "SepalLengthCm": read_measurement("Sepal length"),
        "SepalWidthCm": read_measurement("Sepal width"),
        "PetalLengthCm": read_measurement("Petal length"),
        "PetalWidthCm": read_measurement("Petal width"),
    }])
    print("Predicted species:", model.predict(flower)[0])
    probabilities = model.predict_proba(flower)[0]
    print("\nEstimated probabilities:")
    for species, probability in zip(model.classes_, probabilities):
        print(f"{species}: {probability:.1%}")


if __name__ == "__main__":
    main()
