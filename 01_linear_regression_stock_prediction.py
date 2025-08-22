import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# --- Action Required: Update this path to where you saved the stock data ---
file_path = '2) Stock Prices Data Set.csv' # I see you updated the path, great!

# --- Step 1: Loading the Data ---
try:
    stock_data = pd.read_csv(file_path)
    print("--- Loading and Inspecting Data ---")
    print("First 5 rows of the dataset:")
    print(stock_data.head())
    print("\nInitial Dataset Information:")
    stock_data.info()
    print("-" * 30)

    # --- Step 2: Data Preprocessing & Splitting ---
    print("\n--- Preprocessing and Splitting Data ---")
    print(f"Original dataset shape: {stock_data.shape}")
    stock_data.dropna(inplace=True)
    print(f"Dataset shape after dropping nulls: {stock_data.shape}\n")

    features = ['open', 'high', 'low', 'volume']
    target = 'close'
    X = stock_data[features]
    y = stock_data[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("Shape of X_train:", X_train.shape)
    print("Shape of X_test:", X_test.shape)
    print("Shape of y_train:", y_train.shape)
    print("Shape of y_test:", y_test.shape)
    print("-" * 30)

    # --- Step 3: Training the Model ---
    print("\n--- Training the Linear Regression Model ---")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Model training complete.")
    print("-" * 30)

    # --- Step 4: Evaluating the Model ---
    print("\n--- Evaluating the Model ---")
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R-squared (R²): {r2:.4f}")

    # --- Step 5: Interpreting the Model ---
    print("\n--- Interpreting the Model Coefficients ---")
    coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
    print(coefficients)
    print("-" * 30)

except FileNotFoundError:
    print(f"\nError: The file was not found at the path: {file_path}")
    print("Please make sure the file path is correct and run the code again.")