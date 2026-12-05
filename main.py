#@Lily Adams, Kira St-Gelais, Melanie Kababejian
"""Rocket Project Analysis"""

#to read csv file
import csv
#arrays for scikit-learn
import numpy as np
#scatter plot and line plots
import matplotlib.pyplot as plt
#linear regression
from sklearn.linear_model import LinearRegression
#to measure how well our model fits
from sklearn.linear_model import r2_score
import matplotlib.pyplot as plt #scatter and line plots
import seaborn as sns #density plot


#Load the data
def load_data():
    #create empty lists
    times = []
    velocities = []
    #try to open file
    try:
        with open ("physics_data_rocket.csv", "r", newline="") as file:

            """In the data set, there are two colomns: time(s) and Vy(m/s). Vy represents the vertical (y) componant of the velocity of the rocket"""
            """The data does not need to be cleaned because it comes from an experiment I did in my first semester and there are no missing or invalid data and all values make sense"""

            reader = csv.reader(file)
            next(reader) #skip the header
            for row in reader:
                times.append(float(row[0])) #tramsform text to number
                velocities.append(float(row[1]))

    #handle file if issues
    except FileNotFoundError:
        print("Error: File not found")
        return None, None

    except IndexError:
        print("Error: Index not found")
        return None, None

    except ValueError:
        print("Error: Invalid data")
        return None, None


    return times, velocities



#process the data (graphs/plots)
def process_data(times, velocities):

    #array and reshape
    time = np.array(times)
    velocity = np.array(velocities)
    x = time.reshape(-1, 1)
    y = velocity
    return x, y

# linear regression
def model_data(x, y):

    model = LinearRegression()
    model.fit(x, y)
    m = model.coef_[0] #slope
    b=model.intercept_ #intercept
    #print the slope and intercept
    print(f"Slope: {m:.3f} m/s**2")
    print(f"Intercept: {b:.3f}m/s")

    #predict the velocity for 2 sec (test model)
    new_velocity = model.predict([[2]])
    print(f"2s -> {new_velocity} m/s")


    #Calculate predicted velocities
    y_pred = model.predict(x)

    #print R2
    r2 = r2_score(y, y_pred)
    print(f"R^2: {r2:.3f}")

    return model, y_pred, r2


#Plot linear regression
def plot_regression(x, y, y_pred):
    plt.figure(figsize=(7,5))
    plt.scatter(x, y, color = "purple", s=15, label="Actual Data")
    plt.plot(x, y_pred, color="pink", label="Regression Line")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.title("Linear Regression: Time vs Velocity")
    plt.grid(True)
    plt.legend()
    plt.savefig("linear_regression.png")
    plt.show()

"""
Linear regression relation:
From the graph and the linear regression, we can see that as time passes, the velocity decreases until it reaches 0 and then it becomes negative
This makes sens because this is a physics experiment where we launched a rocket into the air and calculated its vertical velocity componant over time after it reached its maximal height
The data is not perfect because the data analyzer used to convert the video of our rocket into real data was not very precise
The R2 value represents how well the trendline fits the data points
In this case, it is 0.931
"""


