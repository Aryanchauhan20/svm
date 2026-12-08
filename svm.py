import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# STEP 1: LOAD CSV FILE
df = pd.read_csv("dataset.csv")

# STEP 2: CLEAN DATA
df = df.drop_duplicates()

# Remove rows where target is missing
df = df.dropna(subset=[df.columns[-1]])

# Separate input and output
X = df.iloc[:, :-1].copy()
y = df.iloc[:, -1].copy()

# Replace missing numerical values with 0
X = X.fillna(0)

# Replace missing categorical values with Unknown
X = X.fillna("Unknown")

# STEP 3: ENCODING
X = pd.get_dummies(X)

# Encode target if it contains text
if y.dtype == "object":
    y = LabelEncoder().fit_transform(y)

# STEP 4: SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# STEP 5: SCALE DATA FOR SVM
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# STEP 6: SUPPORT VECTOR MACHINE
svm = SVC(kernel="linear")
svm.fit(X_train_scaled, y_train)

svm_pred = svm.predict(X_test_scaled)
svm_acc = accuracy_score(y_test, svm_pred)

# STEP 7: RANDOM FOREST
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# STEP 8: DISPLAY COMPARISON
print("\nSVM Accuracy:", round(svm_acc * 100, 2), "%")
print("Random Forest Accuracy:", round(rf_acc * 100, 2), "%")

if svm_acc > rf_acc:
    print("SVM performs better")
elif rf_acc > svm_acc:
    print("Random Forest performs better")
else:
    print("Both algorithms have equal accuracy")

# STEP 9: PLOT GRAPH
models = ["SVM", "Random Forest"]
accuracy = [svm_acc, rf_acc]

plt.bar(models, accuracy)
plt.xlabel("Algorithms")
plt.ylabel("Accuracy")
plt.title("SVM vs Random Forest Comparison")
plt.ylim(0, 1)

for i in range(2):
    plt.text(i, accuracy[i] + 0.02,
             str(round(accuracy[i] * 100, 2)) + "%", ha="center")

plt.savefig("comparison.png")
plt.show()
