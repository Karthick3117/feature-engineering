import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# 1. Load Dataset
df = pd.read_csv("customer_churn.csv")

# 2. Separate Features and Target
X = df.drop(columns=["customer_id", "churned"])
y = df["churned"]

# 3. Define Feature Columns
numeric_features = [
    "tenure_months",
    "support_tickets",
    "monthly_spend_inr",
    "last_login_days"
]

categorical_features = ["plan_type"]

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 5. Numerical Preprocessing
numeric_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 6. Categorical Preprocessing
categorical_pipe = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Column Transformer
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features)
])

# 8. Create Machine Learning Pipeline
model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# 9. Train Model
model.fit(X_train, y_train)

# 10. Make Predictions
pred = model.predict(X_test)

# 11. Evaluate Model
print("Confusion Matrix:")
print(confusion_matrix(y_test, pred))

print("Classification Report:")
print(classification_report(
    y_test, pred,
    zero_division=0
))

# 12. Feature Importance
importance = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=20,
    random_state=42,
    scoring="f1"
)

ranking = pd.Series(
    importance.importances_mean,
    index=X_test.columns
).sort_values(ascending=False)

print("Feature Importance:")
print(ranking)