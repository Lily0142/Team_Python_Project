import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#Scatter plot
def plot_data(x,y):
    plt.figure(figsize=(7,5))
    plt.scatter(x,y,color="blue", s=15, label="Measured velocity")
    plt.title("Scatter Plot: Rocket Velocity vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.legend()
    plt.savefig("scatter_plot.png", dpi=150, bbox_inches="tight") #save before show
    plt.show()

#Line plot
def plot_line(x,y):
    plt.figure(figsize=(8,5))
    plt.plot(x,y, color="pink", label="Measured velocity")
    #Horizontal line at v = 0 where the line crosses it is the highest point of flight
    plt.axhline(0,color="red", linestyle="--", label="v=0 (highest point)")
    plt.title("Line Plot: Change of the Rocket Velocity Over Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.legend()
    plt.savefig("line_plot.png", dpi=150, bbox_inches="tight")
    plt.show()

#Density plot
def plot_density(y):
    plt.figure(figsize=(7,5))
    sns.kdeplot(x=y, fill=True, color="purple", label="Velocity density")
    plt.title("Density Plot: Distribution of the Rocket Velocity")
    plt.xlabel("Velocity (m/s)")
    plt.ylabel("Density")
    plt.grid(True)
    plt.legend()
    plt.savefig("density_plot.png", dpi=150, bbox_inches="tight")
    plt.show()

#Save Results
def save_results(x,y,y_pred,y_prediction):
    #"w" = write mode
    with open("rocket_results.cvs", "w") as file:
        #Header row with the name and unit of each column
        file.write("time_s,measured_velocity_ms,linear_prediction_ms,polynomial_prediction_ms,"
                   "linear_error_ms, polynomial_error_ms\n")

        #Write the results for each measurement
        for i in range(len(y)):
            t=x[i][0]

            file.write(f"{t}, {y[i]:.4f},{y_pred[i]:.4f}, {y_prediction[i]:.4f},"
                       f"{y[i]-y_pred[i]:.4f},{y[i]-y_prediction[i]:.4f}\n ")
        print("\nResults saved in rocket_results.csv")

"""""#Create the three required plots
plot_data(x,y)
plot_line(x,y)
plot_density(y)

#Save the results in a CSV file
save_results(x,y,y_pred,y_prediction)"""


