import matplotlib.pyplot as plt #scatter and line plots
import seaborn as sns #density plot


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
    #horizontal line at v=0 is where the line crosses it is the highest point of the flight
    plt.axhline(0, color="red", linestyle="--", label="v=0 (highest point)")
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
    #Write mode to create the file (or replace it if it already exists
    with open("rocket_results.csv", "w") as file:
        #Header row with the name and the unit of each column
        file.write("time_s, measured_velocity_ms, linear_prediction_ms, polynomial_prediction_ms,"
                   "linear_error_ms, polynomial_error_ms\n")
        for i in range(len(y)):
            t=x[i][0] #x is a column, so the time is the first element of each row
            #error = measured velocity - predicted velocity
            file.write(f"{t}, {y[i]:.4f}, {y_pred[i]:.4f}, {y_prediction[i]:.4f},"
                       f"{y[i]-y_pred[i]:.4f},{y[i]-y_prediction[i]:.4f}\n")
    print("\nResults saved in rocket_results.csv")