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
    #calculate r^2 value
    r2 = r2_score(y,y_prediction)
    #print r2
    print(f"R^2: {r2:.3f}")
    #predict velocity at same time as linear regression
    predict_velocity = model.predict(poly_features.transform([[3]]))
    print(f"3s -> {predict_velocity[0]:.2f} m/s")
    return poly_features, y_prediction, r2, model

#plot polynomial regression
def plot_polynomial(x,y,y_prediction):
    #polynomial curve added to the graph
    plt.figure(figsize=(8,5))
    plt.scatter(x,y, color="pink", s=15, label="Actual data") #for the data
    plt.plot(x,y_prediction, color = "teal", label="Polynomial curve") #polynomial regression curve
    plt.title("Velocity (m/s) as a function of time (s)")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.legend()
    plt.savefig("plot3_polynomial.png", dpi=150, bbox_inches="tight")
    plt.show()


