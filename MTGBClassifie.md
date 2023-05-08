To run the MTGBClassifier models on a toy dataset, we need to first import the necessary libraries and create a sample dataset. Here is an example code to demonstrate the usage of the model on the sample dataset:

```Python
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from MTGBClassifier import MTGBClassifier
from MTGBRegressor import MTGBRegressor

# create a classification dataset
X_clf, y_clf = make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=42)
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

# create a regression dataset
X_reg, y_reg = make_regression(n_samples=1000, n_features=10, random_state=42)
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# create MTGBClassifier and MTGBRegressor instances
clf = MTGBClassifier(n_estimators=100, max_depth=3, random_state=42)
reg = MTGBRegressor(n_estimators=100, max_depth=3, random_state=42)

# fit the models on the datasets
clf.fit(X_train_clf, y_train_clf)
reg.fit(X_train_reg, y_train_reg)

# predict on the test data
y_pred_clf = clf.predict(X_test_clf)
y_pred_reg = reg.predict(X_test_reg)

# evaluate the models
clf_score = clf.score(X_test_clf, y_test_clf)
reg_score = reg.score(X_test_reg, y_test_reg)

print("MTGBClassifier accuracy:", clf_score)
print("MTGBRegressor RMSE:", reg_score)
```