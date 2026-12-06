def CalculateIQRManually(observations):
  data = sorted(observations)  # Sort the observations.
  N = len(data)  # Calculate the observation count.
  q1Position = 0.25 * (N - 1)  # Calculate the 25th percentile position.
  q3Position = 0.75 * (N - 1)  # Calculate the 75th percentile position.

  # Calculate Q1 using linear interpolation.
  q1Lower = int(q1Position)
  q1Upper = min(q1Lower + 1, N - 1)
  q1Fraction = q1Position - q1Lower
  # Check bounds for Q1.
  if (q1Upper >= N):
    # If upper index is out of bounds, use the last element.
    q1Value = data[-1]
  else:
    q1Value = (
      data[q1Lower] +
      q1Fraction * (data[q1Upper] - data[q1Lower])
    )

  # Calculate Q3 using linear interpolation.
  q3Lower = int(q3Position)
  q3Upper = min(q3Lower + 1, N - 1)
  q3Fraction = q3Position - q3Lower
  # Check bounds for Q3.
  if (q3Upper >= N):
    # If upper index is out of bounds, use the last element.
    q3Value = data[-1]
  else:
    q3Value = (
      data[q3Lower] +
      q3Fraction * (data[q3Upper] - data[q3Lower])
    )

  iqrValue = q3Value - q1Value  # Calculate the IQR.
  # Calculate the lower and upper fences for outlier detection.
  lowerFence = q1Value - 1.5 * iqrValue
  upperFence = q3Value + 1.5 * iqrValue
  # Return the calculation details.
  return {
    "Q1"        : q1Value,
    "Q3"        : q3Value,
    "IQR"       : iqrValue,
    "LowerFence": lowerFence,
    "UpperFence": upperFence
  }


# Define the example observations.
exampleObservations = [
  0.79, 0.80, 0.81, 0.82, 0.82,
  0.83, 0.84, 0.85, 0.86, 0.95
]

# Calculate the IQR manually.
iqrResult = CalculateIQRManually(exampleObservations)
# Print the IQR calculation results.
print("Q1 (25th Percentile):", round(iqrResult["Q1"], 4))
print("Q3 (75th Percentile):", round(iqrResult["Q3"], 4))
print("IQR:", round(iqrResult["IQR"], 4))
print("Lower Fence:", round(iqrResult["LowerFence"], 4))
print("Upper Fence:", round(iqrResult["UpperFence"], 4))

# Verify using numpy.
import numpy as np

q1Numpy = np.percentile(exampleObservations, 25)
q3Numpy = np.percentile(exampleObservations, 75)
iqrNumpy = q3Numpy - q1Numpy
print(f"\nNumpy Q1: {q1Numpy:.4f}")
print(f"Numpy Q3: {q3Numpy:.4f}")
print(f"Numpy IQR: {iqrNumpy:.4f}")
