import numpy as np


def CalculateGeometricMedianManually(
  observations,
  maxIter=100,
  tol=1e-7
):
  # Convert observations to numpy array.
  data = np.asarray(observations)
  # Handle univariate case by reshaping.
  if (data.ndim == 1):
    data = data.reshape(-1, 1)
  # Initialize estimate at arithmetic mean.
  estimate = np.mean(data, axis=0)
  # Iterate using Weiszfeld algorithm.
  for iteration in range(maxIter):
    # Compute distances from current estimate.
    distances = np.linalg.norm(data - estimate, axis=1)
    # Avoid division by zero for points at estimate.
    distances = np.maximum(distances, tol)
    # Compute weights as inverse distances.
    weights = 1.0 / distances
    # Update estimate as weighted mean.
    newEstimate = (
      np.sum(weights[:, np.newaxis] * data, axis=0) /
      np.sum(weights)
    )
    # Check convergence.
    if (np.linalg.norm(newEstimate - estimate) < tol):
      break
    # Update estimate for next iteration.
    estimate = newEstimate
  # Return the calculation details.
  return {
    "GeometricMedian": estimate.flatten() if (estimate.ndim > 1) else estimate,
    "Iterations"     : iteration + 1,
    "Converged"      : iteration < maxIter - 1
  }


# Define example 1D observations with outlier.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.50
]

# Calculate geometric median manually.
geomMedianResult = CalculateGeometricMedianManually(exampleObservations)

# Print results.
print("Geometric Median Calculation:")
print("- Estimate:", round(geomMedianResult["GeometricMedian"][0], 4))
print("- Iterations:", geomMedianResult["Iterations"])
print("- Converged:", geomMedianResult["Converged"])

# Compare with arithmetic mean and median.
arithMean = np.mean(exampleObservations)
median = np.median(exampleObservations)
print("Arithmetic Mean:", round(arithMean, 4))
print("Median:", round(median, 4))
print("Geometric Median:", round(geomMedianResult["GeometricMedian"][0], 4))
