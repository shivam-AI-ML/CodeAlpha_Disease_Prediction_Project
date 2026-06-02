import matplotlib.pyplot as plt

models = [
    "Cancer",
    "Heart",
    "Diabetes"
]

accuracy = [
    96,
    85,
    72
]

plt.bar(models, accuracy)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.show()