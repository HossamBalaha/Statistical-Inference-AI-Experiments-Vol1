def CalculateMedianManually(observations):
  # Create a sorted copy of the observations.
  sortedObservations = sorted(observations)
  # Calculate the observation count.
  observationCount = len(sortedObservations)
  # Calculate the middle index.
  middleIndex = observationCount // 2
  # Check if the count is odd.
  if (observationCount % 2 == 1):
    # Get the middle value for odd count.
    medianValue = sortedObservations[middleIndex]
    # Set the calculation method.
    calculationMethod = "Middle value (odd n)"
  else:
    # Get the two middle values for even count.
    lowerMiddle = sortedObservations[middleIndex - 1]
    # Get the upper middle value.
    upperMiddle = sortedObservations[middleIndex]
    # Calculate the average of two middle values.
    medianValue = (lowerMiddle + upperMiddle) / 2.0
    # Set the calculation method.
    calculationMethod = "Average of two middle values (even n)"
  # Return the calculation details.
  return {
    "SortedObservations": sortedObservations,
    "ObservationCount"  : observationCount,
    "MedianValue"       : medianValue,
    "CalculationMethod" : calculationMethod
  }


# Define the example observations with odd count.
oddObservations = [0.82, 0.85, 0.81, 0.84, 0.83]
# Define the example observations with even count.
evenObservations = [0.82, 0.85, 0.81, 0.84, 0.83, 0.80]

# Calculate the median for odd count.
oddMedianResult = CalculateMedianManually(oddObservations)
# Print the odd count results.
print("Odd Count (n=5):")
print("Sorted:", oddMedianResult["SortedObservations"])
print(oddMedianResult["CalculationMethod"])
print("Median:", round(oddMedianResult["MedianValue"], 4))

# Calculate the median for even count.
evenMedianResult = CalculateMedianManually(evenObservations)
# Print the even count results.
print("\nEven Count (n=6):")
print("Sorted:", evenMedianResult["SortedObservations"])
print(evenMedianResult["CalculationMethod"])
print("Median:", round(evenMedianResult["MedianValue"], 4))

# Verify using numpy.
import numpy as np

print(f"\nNumpy Verification (odd): {np.median(oddObservations):.4f}")
print(f"Numpy Verification (even): {np.median(evenObservations):.4f}")
