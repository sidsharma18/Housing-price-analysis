import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score


# 1.Load The Dataset
housing = pd.read_csv("housing.csv")

#2.Create a stratified test_set
housing['income_cat'] = pd.cut(
    housing["median_income"],
    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
    labels=[1, 2, 3, 4, 5]
)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_set = housing.loc[train_index].drop('income_cat', axis =1)
    strat_test_set = housing.loc[test_index].drop('income_cat', axis =1)


#3.We will work on the copy of train data
housing = strat_train_set.copy()

#4. Seprate Predictors and labels
housing_labels = housing['median_house_value'].copy()
housing = housing.drop('median_house_value', axis=1)

#print(housing, housing_labels)

#5. Seprate Numrerical and categorical Columns
num_attributes = housing.drop('ocean_proximity',axis=1).columns.tolist()
catt_attributes= ['ocean_proximity']

#6. Lets Make the Pipeline for numerical Columns
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
])

#7. Lets make the pipeline for Categorical Columns
cat_pipeline = Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

#8. Final Pipeline
full_pipeline = ColumnTransformer([
    ('num', num_pipeline, num_attributes),
    ('cat', cat_pipeline, catt_attributes),
]) 

#9 Tranform of Data
housing_prepared = full_pipeline.fit_transform(housing)
#print(housing_prepared.shape)


#9. Train the Model

#linear Regression
len_reg = LinearRegression()
len_reg.fit(housing_prepared, housing_labels)

#RandomForest
ran_reg = RandomForestRegressor(random_state=42)
ran_reg.fit(housing_prepared,housing_labels)

#DecesionTree
dec_reg = DecisionTreeRegressor(random_state=42)
dec_reg.fit(housing_prepared,housing_labels)

#Model Predicting
len_predict =len_reg.predict(housing_prepared)
ran_predict =ran_reg.predict(housing_prepared)
dec_predict =dec_reg.predict(housing_prepared)

#calculate RMSE
len_rmse = root_mean_squared_error(housing_labels, len_predict)
ran_rmse = root_mean_squared_error(housing_labels, ran_predict)
#dec_rmse = root_mean_squared_error(housing_labels, dec_predict)
tree_rmses = -cross_val_score(dec_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)

print(f"the root mean squared error of linear reg {len_rmse}")
print(f"the root mean squared error of RandomForest reg {ran_rmse}")
#print(f"the root mean squared error of Decison reg {dec_rmse}")
print(pd.Series(tree_rmses).describe())
