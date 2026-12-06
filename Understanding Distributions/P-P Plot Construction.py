import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def ConstructPPPlot(observations, theoreticalDist="norm"):
  sortedData = np.sort(observations)  # Sort observations.
  n = len(sortedData)  # Get the number of observations.
  # Compute empirical probabilities.
  empiricalProb = np.arange(1, n + 1) / n
  # Compute theoretical probabilities.
  if (theoreticalDist == "norm"):
    meanVal = np.mean(sortedData)
    stdVal = np.std(sortedData, ddof=1)
    theoreticalProb = stats.norm.cdf(
      sortedData, loc=meanVal, scale=stdVal
    )
  else:  # Raise an error for unsupported distributions.
    raise ValueError(
      "Only the normal distribution is currently supported."
    )

  # Create P-P plot.
  fig, ax = plt.subplots(figsize=(6, 6))
  ax.scatter(theoreticalProb, empiricalProb, alpha=0.6)
  ax.plot([0, 1], [0, 1], "r--", linewidth=2, label="Reference Line")
  ax.set_xlabel("Theoretical Probability", fontsize=14)
  ax.set_ylabel("Empirical Probability", fontsize=14)
  ax.set_title("P-P Plot", fontsize=16)  # Set the title of the plot.
  ax.legend()  # Add a legend to the plot.
  ax.grid(True, alpha=0.3)  # Add a grid to the plot.
  plt.tight_layout()  # Adjust the layout.
  plt.savefig("[UD] PP Plot Example.pdf")
  plt.show()  # Display the figure.
  plt.close()  # Close the figure.

  return {
    "TheoreticalProb": theoreticalProb,
    "EmpiricalProb"  : empiricalProb
  }


# Example usage.
exampleData = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]
ppResult = ConstructPPPlot(exampleData)
