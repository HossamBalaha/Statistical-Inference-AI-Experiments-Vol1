import matplotlib.pyplot as plt
from statsmodels.distributions.empirical_distribution import ECDF


def ConstructEmpiricalCDFManually(data):
  ecdfResults = {}  # Initialize the ECDF results dictionary.
  ecdfResults["SampleSize"] = len(data)  # Store the sample size.
  sortedData = sorted(data)  # Sort the data in ascending order.
  ecdfResults["SortedData"] = sortedData  # Store the sorted data.
  # Initialize the cumulative proportions list.
  cumulativeProportions = []
  # Calculate the cumulative proportion for each observation.
  for i in range(len(sortedData)):
    # Calculate the cumulative proportion.
    proportion = (i + 1) / len(sortedData)
    # Append the cumulative proportion.
    cumulativeProportions.append(proportion)
  # Store the cumulative proportions.
  ecdfResults["CumulativeProportions"] = cumulativeProportions
  ecdfPairs = []  # Create the ECDF pairs.
  # Iterate through each sorted observation.
  for i in range(len(sortedData)):
    # Create the ECDF pair.
    pair = (sortedData[i], cumulativeProportions[i])
    ecdfPairs.append(pair)  # Append the ECDF pair.
  ecdfResults["ECDFPairs"] = ecdfPairs  # Store the ECDF pairs.
  return ecdfResults  # Return the ECDF results.


# Define the example data.
exampleData = [0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84]

# Construct the empirical CDF manually.
results = ConstructEmpiricalCDFManually(exampleData)
print("Manual Empirical CDF Construction:")
print("- Sample Size:", results["SampleSize"])
print("- Sorted Data:", [round(x, 4) for x in results["SortedData"]])
print(
  "- Cumulative Proportions:",
  [round(p, 4) for p in results["CumulativeProportions"]]
)
print("- ECDF Pairs:")
# Iterate through each ECDF pair.
for pair in results["ECDFPairs"]:
  print(f"-- ({pair[0]:.4f}, {pair[1]:.4f})")  # Print each ECDF pair.

ecdfObject = ECDF(exampleData)  # Create the ECDF object.
print(f"\nStatsmodels Verification:")
print("- ECDF at 0.82:", round(ecdfObject(0.82), 4))
print("- ECDF at 0.85:", round(ecdfObject(0.85), 4))

# Plot the manual empirical CDF.
plt.step(
  results["SortedData"],
  results["CumulativeProportions"],
  where="post",
  label="Manual ECDF"
)
# Plot the statsmodels ECDF for verification.
plt.step(
  ecdfObject.x,
  ecdfObject.y,
  where="post",
  label="Statsmodels ECDF",
  linestyle="--"
)
plt.xlabel("Value", fontsize=14)  # Set the x-axis label.
# Set the y-axis label.
plt.ylabel("Cumulative Proportion", fontsize=14)
# Set the plot title.
plt.title("Empirical CDF of Example Data", fontsize=16)
plt.grid()  # Add a grid to the plot.
plt.legend()  # Add a legend.
plt.tight_layout()  # Adjust the layout.
plt.savefig("[UD] Empirical CDF Example.pdf")  # Save the figure.
plt.show()  # Display the figure.
plt.close()  # Close the figure.
