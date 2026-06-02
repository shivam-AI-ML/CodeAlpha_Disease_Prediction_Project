from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

for i,name in enumerate(data.feature_names):
    print(i+1, name)