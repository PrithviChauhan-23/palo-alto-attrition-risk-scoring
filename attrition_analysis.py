import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(path: str = "Palo Alto Networks.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    drop_cols = [c for c in ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"] if c in df.columns]
    return df.drop(columns=drop_cols)


def train_and_compare(df: pd.DataFrame):
    target = "Attrition"
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    rows = []
    fitted = {}
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "F1": round(f1_score(y_test, preds), 4),
            "ROC_AUC": round(roc_auc_score(y_test, probs), 4),
        })
        fitted[name] = pipe
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, digits=4))

    results = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False)
    print("\n=== Summary Comparison ===")
    print(results.to_string(index=False))
    return results, fitted


if __name__ == "__main__":
    data = load_data()
    print(f"Loaded shape: {data.shape} | Attrition rate: {data['Attrition'].mean():.2%}")
    train_and_compare(data)
