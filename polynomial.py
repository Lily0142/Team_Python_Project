import matplotlib.pyplot as plt #required for scatter plot
from sklearn.linear_model import LinearRegression #required for linear regression
from sklearning.preprocessing import PolynomialFeatures #required for polynomial regression
from sklearn.metrics import r2_score #to measure how good a model fits

#Polynomial regression
def polynomial_regression(x,y,degree=2):
    #This function creates a best fit curve to predict y
    poly_features = PolynomialFeatures(degree=degree)
    x_poly = poly_features.fit_transform(x)
    model = LinearRegression()
    model.fit(x_poly, y)
    y_prediction = model.predict(x_poly)
    return poly_features, y_predictions
