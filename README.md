# Task 7: Decision Tree - Titanic Dataset

## 📌 Objective

Build a Decision Tree model using the Titanic dataset to predict whether a passenger survived or not.

---

## 🛠 Tools & Technologies

* Python
* Scikit-learn
* Pandas
* Matplotlib

---

## 📂 Dataset

* Titanic Dataset (`titanic_sample.csv`)
* Features used:

  * Pclass (Passenger Class)
  * Sex
  * Age
  * Fare
* Target:

  * Survived (0 = No, 1 = Yes)

---

## ⚙️ Steps to Implement

1. Load the dataset using Pandas
2. Encode categorical data (Sex column)
3. Split dataset into training and testing sets
4. Train the Decision Tree Classifier
5. Predict on test data
6. Evaluate model performance
7. Visualize the decision tree

---

## 📊 Deliverables

* Trained Decision Tree Model
* Tree Visualization Plot
* Accuracy Score
* Precision Score

---

## 📈 Evaluation Metrics

* **Accuracy**: Measures overall correctness of the model
* **Precision**: Measures how many predicted positives are actually correct

---

## 🧠 Key Concepts

### Gini Impurity

* A metric used to measure the impurity or randomness in the dataset
* Value ranges from 0 (pure) to 1 (impure)
* Lower Gini means better split

### Pruning in Decision Trees

* Technique to reduce overfitting
* Removes unnecessary branches
* Improves model generalization

---

## 🎯 Final Outcome

The intern understands:

* Hierarchical data splitting
* Decision boundaries
* Model evaluation techniques

---

## ❓ Interview Questions

1. What is a Decision Tree?
2. What is Gini Impurity?
3. How does a Decision Tree split data?
4. What is pruning?
5. Difference between overfitting and underfitting?
6. How do you evaluate a classification model?

---

## 🚀 How to Run

```bash
python task7.py
```

---
