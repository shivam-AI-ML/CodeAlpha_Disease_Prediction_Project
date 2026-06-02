from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

print("Total Features:", len(data.feature_names))

for feature in data.feature_names:
    print(feature)