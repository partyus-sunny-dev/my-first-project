# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# LOAD REAL DATASET

movie_data = pd.read_csv("IMDb Movies India (1).csv",encoding='latin1')

print(movie_data.head())
# CLEAN DATA

movie_data.dropna(inplace=True)

movie_data['Votes'] = movie_data['Votes'].astype(str).str.replace(',', '')
movie_data['Votes'] = movie_data['Votes'].astype(int)

movie_data['Duration'] = movie_data['Duration'].str.replace(' min', '')
movie_data['Duration'] = movie_data['Duration'].astype(int)

movie_data['Year'] = movie_data['Year'].astype(str).str.replace(r'[()]', '', regex=True)
movie_data['Year'] = movie_data['Year'].astype(int)

# ==============================
# TOP 10 MOVIES
# ==============================

top_movies = movie_data.sort_values(by='Rating', ascending=False).head(10)

print(top_movies[['Name', 'Rating']])

plt.figure(figsize=(10,5))
sns.barplot(data=top_movies, x='Rating', y='Name')

plt.title("Top 10 Movies by Rating")
plt.show()

# ==============================
# MACHINE LEARNING
# ==============================

label = LabelEncoder()

movie_data['Genre'] = label.fit_transform(movie_data['Genre'])
movie_data['Director'] = label.fit_transform(movie_data['Director'])
movie_data['Actor 1'] = label.fit_transform(movie_data['Actor 1'])
movie_data['Actor 2'] = label.fit_transform(movie_data['Actor 2'])
movie_data['Actor 3'] = label.fit_transform(movie_data['Actor 3'])

X = movie_data[['Year', 'Duration', 'Votes', 'Genre',
                'Director', 'Actor 1', 'Actor 2', 'Actor 3']]

y = movie_data['Rating']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nR2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# ==============================
# ACTUAL VS PREDICTED
# ==============================

plt.figure(figsize=(10,5))

plt.plot(y_test.values[:100], label='Actual Ratings')
plt.plot(y_pred[:100], label='Predicted Ratings')

plt.legend()

plt.title("Actual vs Predicted Ratings")

plt.show()