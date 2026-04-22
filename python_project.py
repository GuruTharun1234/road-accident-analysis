import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load the dataset
df = pd.read_csv("indian_roads_dataset.csv")
print(df.head())

# 2. Basic Statistics Inspection
print("\nRoad Dataset Info")
print(df.info())
print("\nSatistical Data")
print(df.describe())
print(df.describe().T)
print(df.shape)
print(df.columns)


# 3. Handle missing values 
# Fill 'festival' NaNs first (None means no festival) to avoid dropping almost all rows
print(df.isnull().sum())
print(df.isnull().sum().sum())
df['festival'] = df['festival'].fillna('None')
df = df.dropna()


# 4. Remove duplicates
df = df.drop_duplicates()

print(df.isnull().sum())
# 5. Unique Values
print("\nUnique States:", df["state"].nunique())
print("Unique States:", df["state"].unique())

print("\nUnique Road Types:", df["road_type"].nunique())
print("Unique Road Types:", df["road_type"].unique())

# 6. Most Risky Cities (Highest Avg Risk Score)
print("\nTop 5 Most Risky Cities")
print(df.groupby('city')['risk_score'].mean().sort_values(ascending=False).head())

# 7. Safest Cities (Lowest Avg Risk Score)
print("\nTop 5 Safest Cities")
print(df.groupby('city')['risk_score'].mean().sort_values().head())

# 8. Extreme Risk cases (95th percentile)
threshold = df['risk_score'].quantile(0.95)
extreme = df[df['risk_score'] > threshold]
print(f"\nExtreme Risk Cases (Score > {threshold:.2f})")
print(extreme.head())

# 9. Correlation Heatmap
plt.figure(figsize=(10, 8))
# Selecting numeric columns for correlation
corr_cols = ['hour', 'lanes', 'traffic_signal', 'temperature', 'vehicles_involved', 'casualties', 'risk_score']
sns.heatmap(df[corr_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Between Road Factors and Risk")
plt.show()


# 10. Top 10 Most Risky Cities Bar Chart
plt.figure(figsize=(10, 6))
city_risk = df.groupby('city')['risk_score'].mean().sort_values(ascending=False).head(10)
city_risk.plot(kind='bar', color='salmon')
plt.title("Top 10 Most Risky Cities")
plt.xlabel("City")
plt.ylabel("Average Risk Score")
plt.xticks(rotation=45)
plt.show()

# 11. Causes of Accidents Pie Chart
plt.figure(figsize=(8, 8))
cause_counts = df['cause'].value_counts()
plt.pie(cause_counts, labels=cause_counts.index, autopct='%1.1f%%')
plt.title("Distribution of Accident Causes")
plt.show()

# 12. Mean Risk Score by Road Type
print("\nMean Risk Score by Road Type")
print(df.groupby('road_type')['risk_score'].mean())

# 13. Train-Test Split for Linear Regression
# We predict 'risk_score' (target) based on 'casualties' (feature)
X = df[['casualties']]
y = df['risk_score']

# Splitting data: 80% for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 14. Model Training (Fitting only on the Training data)
model = LinearRegression()
model.fit(X_train, y_train)

# 15. Model Prediction and Evaluation (Using the Testing data)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Linear Regression")
print(f"Training Data Count: {len(X_train)}")
print(f"Testing Data Count: {len(X_test)}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared Score: {r2:.4f}")
print(f"Model Equation: Risk Score = ({model.coef_[0]:.4f} * Casualties) + {model.intercept_:.4f}")

# 16. Outlier Detection using z_score Method
#Visualization to check skewness using histogram
df.hist(bins=20,color='red', grid=True, edgecolor="black")
plt.title("Histogram of Numeric Features in indian_roads_dataset Dataset")
plt.show()
numeric_df = df.select_dtypes(include=np.number)
skewness = numeric_df.skew()
print("\nSkewness of Numeric Features:\n", skewness)
numeric_df = df[["temperature", "vehicles_involved", "risk_score", "lanes"]]



# Calculate mean and std
mean = numeric_df.mean()
std = numeric_df.std()

# Compute Z-score
z_score = abs((numeric_df - mean) / std)

threshold = 3
outlier_z = df[z_score>threshold]


print("Outlier detection using Z-score:")
print(outlier_z)
# 17. Visualization: Linear Regression Scatter Plot
plt.figure()
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.title("casualties vs risk_score")
plt.xlabel("casualties")
plt.ylabel("risk_score")
plt.show()
