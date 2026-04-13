#step1
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def preprocess_data(path='C:/Users/User/Desktop/heart.csv'):
    # 1. Load data
    df = pd.read_csv(path)

    # 2. Handle missing values
    df = df.fillna(df.median(numeric_only=True))

    # ✅ 3. Encoding
    df = pd.get_dummies(df, drop_first=True)

    # 4. Separate features and target
    X = df.drop("target", axis=1)
    y = df["target"]

    # 5. Scaling
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=X.columns)

    # 6. Combine again
    cleaned_df = pd.concat([X, y], axis=1)

    #  7. Feature Selection
    corr = cleaned_df.corr()['target'].abs().sort_values(ascending=False)
    selected_features = corr[corr > 0.1].index
    cleaned_df = cleaned_df[selected_features]

    # 8. Save cleaned data
    cleaned_df.to_csv("cleaned_data.csv", index=False)

    print("✅ Data processed successfully!")
    return cleaned_df


if __name__ == "__main__":
    preprocess_data()