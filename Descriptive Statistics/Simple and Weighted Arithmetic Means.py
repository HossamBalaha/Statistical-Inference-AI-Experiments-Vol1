def CalculateMeanManually(observations):
  totalSum = 0.0  # Initialize the sum variable.
  observationCount = 0  # Initialize the count variable.
  # Iterate through each observation.
  for observation in observations:
    totalSum += observation  # Add the observation to the total sum.
    observationCount += 1  # Increment the observation count.
  # Compute the mean only if observations are present.
  if (observationCount > 0):
    # Divide the total sum by the number of observations.
    meanValue = totalSum / observationCount
  else:
    # Return zero to prevent division-by-zero errors.
    meanValue = 0.0
  # Return the calculation details.
  return {
    "TotalSum"        : totalSum,
    "ObservationCount": observationCount,
    "Mean"            : meanValue
  }


def CalculateWeightedMeanManually(observations, weights):
  weightedSum = 0.0  # Initialize the weighted sum variable.
  totalWeight = 0.0  # Initialize the total weight variable.
  # Verify observations and weights have matching lengths.
  if (len(observations) != len(weights)):
    raise ValueError("Observations and weights must have equal length.")
  # Iterate through each observation-weight pair.
  for observation, weight in zip(observations, weights):
    # Accumulate the weighted observation.
    weightedSum += observation * weight
    totalWeight += weight  # Accumulate the total weight.
  # Calculate the weighted mean (handle division by zero).
  if (totalWeight > 0):
    # Divide the weighted sum by the total weight.
    weightedMeanValue = weightedSum / totalWeight
  else:
    # Return zero to prevent division-by-zero errors.
    weightedMeanValue = 0.0
  # Return the calculation details.
  return {
    "WeightedSum" : weightedSum,
    "TotalWeight" : totalWeight,
    "WeightedMean": weightedMeanValue
  }


# Define the example observations (e.g., model accuracy across runs).
exampleObservations = [0.82, 0.85, 0.81, 0.84, 0.83]

# Calculate the simple mean manually.
meanResult = CalculateMeanManually(exampleObservations)
# Print the manual calculation results.
print("=== Simple Arithmetic Mean ===")
print("Total Sum:", round(meanResult["TotalSum"], 4))
print("Observation Count:", meanResult["ObservationCount"])
print("Mean Value:", round(meanResult["Mean"], 4))

# Define example weights (e.g., number of test samples per dataset).
exampleWeights = [100, 150, 80, 120, 110]

# Calculate the weighted mean manually.
weightedMeanResult = CalculateWeightedMeanManually(
  exampleObservations, exampleWeights
)
# Print the weighted mean calculation results.
print(f"\n=== Weighted Arithmetic Mean ===")
print("Weighted Sum:", round(weightedMeanResult["WeightedSum"], 4))
print("Total Weight:", round(weightedMeanResult["TotalWeight"], 4))
print("Weighted Mean:", round(weightedMeanResult["WeightedMean"], 4))

# Verify using numpy.
import numpy as np

# Calculate the simple mean using numpy.
numpyMean = np.mean(exampleObservations)
# Calculate the weighted mean using numpy.
numpyWeightedMean = np.average(exampleObservations, weights=exampleWeights)
# Print the numpy verification.
print(f"\n=== Verification ===")
print(f"Numpy Simple Mean: {numpyMean:.4f}")
print(
  "Match (Simple):",
  abs(meanResult["Mean"] - numpyMean) < 0.0001
)
print(f"Numpy Weighted Mean: {numpyWeightedMean:.4f}")
print(
  "Match (Weighted):",
  abs(weightedMeanResult["WeightedMean"] - numpyWeightedMean) < 0.0001
)
