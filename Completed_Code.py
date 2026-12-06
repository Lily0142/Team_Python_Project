#@authors: Lily Adams, Kira St-Gelais, Melanie Kababejian
"""Rocket Project Analysis"""

import csv #to read csv file
import numpy as np #arrays for scikit-learn
import matplotlib.pyplot as plt #scatter plot and line plots
from sklearn.linear_model import LinearRegression #linear regression
from sklearn.preprocessing import PolynomialFeatures #polynomial regression
from sklearn.metrics import r2_score #to measure how well our model fits
import matplotlib.pyplot as plt #scatter and line plots
import seaborn as sns #density plot


#Load the data
def load_data():
    #read the CSV file and return times (s) and velocities (m/s)
    #create empty lists
    times = []
    velocities = []
    #try to open file and handle problems
    try:
        with open ("physics_data_rocket.csv", "r", newline="") as file:

            """In the data set, there are two columns: time(s) and Vy(m/s). Vy represents the vertical (y) component of the velocity of the rocket."""
            """The data does not need to be cleaned because it comes from an experiment I did in my first semester and there are no missing or invalid data and all values make sense."""

            reader = csv.reader(file)
            next(reader) #skip the header row
            for row in reader:
                times.append(float(row[0])) #transform text to number
                velocities.append(float(row[1]))

    #handle file if issues
    except FileNotFoundError:
        print("Error: File not found")
        return None, None

    except IndexError:
        print("Error: Each row needs a time and a velocity")
        return None, None

    except ValueError:
        print("Error: Invalid data (a value is not a number)")
        return None, None

    return times, velocities

#process the data
def process_data(times, velocities):
    #check the data and return x (times as a column) and y (velocities)
    #check for suspicious values (negative time or an impossible velocity)
    problems=0
    for i in range(len(times)):
        if times[i] < 0 or abs(velocities[i]) > 1000:
            problems += 1
    print("Suspicious values found:", problems)

    #array and reshape
    time = np.array(times)
    velocity = np.array(velocities)
    x = time.reshape(-1, 1)
    y = velocity

    #numerical summary of the velocity
    print("\nVelocity summary")
    print("Observations used:", len(y))
    print("Minimum:", round(y.min(), 2), "m/s")
    print("Maximum:", round(y.max(), 2), "m/s")
    print("Mean:", round(y.mean(), 2), "m/s")

    return x, y

#linear regression
def model_data(x, y):
    #fit a linear regression model and return the model, predicted velocities and R2
    model = LinearRegression()
    model.fit(x, y)
    m = model.coef_[0] #slope (average acceleration)
    b=model.intercept_ #intercept
    #print the slope and intercept
    print(f"Slope: {m:.3f} m/s²")
    print(f"Intercept: {b:.3f} m/s")

    #predict the velocity for 2 sec (test model)
    new_velocity = model.predict([[2]])
    print(f"2s -> {new_velocity[0]:.2f} m/s")

    #Calculate predicted velocities
    y_pred = model.predict(x)

    #print R2
    r2 = r2_score(y, y_pred)
    print(f"R²: {r2:.3f}")

    return model, y_pred, r2


#Plot linear regression
def plot_regression(x, y, y_pred, r2):
    #plot the data and the linear regression line
    plt.figure(figsize=(7,5))
    plt.scatter(x, y, color = "purple", s=15, label="Actual Data")
    plt.plot(x, y_pred, color="pink", label=f"Regression Line (R² = {r2:.3f})")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.title("Linear Regression: Time vs Velocity")
    plt.grid(True)
    plt.legend()
    plt.savefig("plot4_linear.png", dpi=150, bbox_inches="tight")
    plt.show()

"""
Linear regression relation:
From the graph and the linear regression, we can see that as time passes, the velocity decreases until it reaches 0 and then it becomes negative.
This makes sense because this is a physics experiment where we launched a rocket into the air and calculated its vertical velocity component over time after it reached its maximal height.
The data is not perfect because the data analyzer used to convert the video of our rocket into real data was not very precise.
The R² value represents how well the trendline fits the data points.
In this case, it is 0.931.
"""

#plot the data (scatter plot)
def plot_data(x, y):
    #Scatter plot of the measured velocity against time
    plt.figure(figsize=(7,5))
    plt.scatter(x,y,color="magenta", s=15, label="Measured velocity")
    plt.title("Rocket Velocity vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.legend()
    plt.savefig("plot1_scatter.png", dpi=150, bbox_inches="tight") #save figure
    plt.show()

#plot the line plot
def plot_line(x,y):
    #Line plot of the measured velocity to show how it changes over time
    plt.figure(figsize=(8,5))
    plt.plot(x,y,color="teal", label="Measured velocity")
    #horizontal line at v=0, where the line crosses it is the highest point of the flight
    plt.axhline(0, color="red", linestyle="--", label="v = 0 m/s (highest point)")
    plt.title("Change of the Rocket Velocity Over Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.legend()
    plt.savefig("plot2_line.png", dpi=150, bbox_inches="tight") #save figure
    plt.show()

#plot the density plot
def plot_density(y):
    #Density plot of the velocity values
    plt.figure(figsize=(7,5))
    sns.kdeplot(x=y, fill=True, color="purple", label="Velocity density")
    plt.title("Distribution of the Rocket Velocity")
    plt.xlabel("Velocity (m/s)")
    plt.ylabel("Density")
    plt.grid(True)
    plt.legend()
    plt.savefig("plot3_density.png", dpi=150, bbox_inches="tight")
    plt.show()

#save the results
def save_results(x,y,y_pred,y_prediction):
    #Write the measured and predicted velocities to a CSV file using open() and write()
    #Write mode to create the file (or replace it if it already exists)
    with open("rocket_results.csv", "w") as file:
        #Header row with the name and the unit of each column
        file.write("time_s,measured_velocity_ms,linear_prediction_ms,polynomial_prediction_ms,"
                   "linear_error_ms,polynomial_error_ms\n")
        for i in range(len(y)):
            t=x[i][0] #x is a column, so the time is the first element of each row
            #error = measured velocity - predicted velocity
            file.write(f"{t},{y[i]:.4f},{y_pred[i]:.4f},{y_prediction[i]:.4f},"
                       f"{y[i]-y_pred[i]:.4f},{y[i]-y_prediction[i]:.4f}\n")
    print("\nResults saved in rocket_results.csv")


#Polynomial regression
def polynomial_regression(x,y,degree=2):
    #This function creates a best fit curve to predict y
    poly_features = PolynomialFeatures(degree=degree)
    x_poly = poly_features.fit_transform(x)
    model = LinearRegression()
    model.fit(x_poly, y)
    y_prediction = model.predict(x_poly)
    r2 = r2_score(y,y_prediction) #calculate R² value

    #print the equation and R2
    print(f"v={model.coef_[2]:.2f} * t² {model.coef_[1]:+.2f} * t {model.intercept_:+.2f}")
    print(f"R²: {r2:.3f}")

    #predict velocity at same time as linear regression
    new_velocity = model.predict(poly_features.transform([[2]]))
    print(f"2s -> {new_velocity[0]:.2f} m/s")

    return poly_features, y_prediction, r2, model

#plot polynomial regression
def plot_polynomial(x,y,y_pred, y_prediction, r2_linear, r2_poly):
    #polynomial curve added to the graph
    plt.figure(figsize=(8,5))
    plt.scatter(x,y, color="pink", s=15, label="Actual data") #for the data
    plt.plot(x,y_pred, color="orange", linestyle="--", label=f"Linear model (R² = {r2_linear:.3f})")
    plt.plot(x,y_prediction, color = "teal", label=f"Polynomial model (R² = {r2_poly:.3f})") #polynomial regression curve
    plt.title("Velocity (m/s) as a function of time (s)")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.legend()
    plt.savefig("plot5_polynomial.png", dpi=150, bbox_inches="tight")
    plt.show()

#main function to call back other functions in the right order
def main():
    #loading the data from csv file
    times, velocities = load_data()
    #if file does not load
    if times is None or velocities is None:
        return

    #process the data
    x,y = process_data(times, velocities)
    #display a scatter plot of the data
    plot_data(x,y)
    #display line and density plot
    plot_line(x,y)
    plot_density(y)

    #call back to linear regression and plot prediction line
    print("\nLinear regression") #title
    model, y_pred, r2_linear = model_data(x,y)
    plot_regression(x,y,y_pred, r2_linear)

    #Call back to polynomial regression and plot prediction curve
    print("\nPolynomial regression (degree = 2)") #title
    poly_features, y_prediction, r2_poly, poly_model = polynomial_regression(x,y,2)
    plot_polynomial(x,y,y_pred, y_prediction, r2_linear, r2_poly)

    #compare two models
    if r2_poly > r2_linear:
        print("\nThe polynomial model fits the data better than the linear model because it has a higher R² "
              "than the linear model.")
    elif r2_poly < r2_linear:
        print("\nThe polynomial model does not fit better than the linear model because the linear model has a "
              "higher R² than the polynomial model.")
    else:
        print("\nBoth models have the same R².")

    #Save results in csv file
    save_results(x,y,y_pred,y_prediction)

main()
