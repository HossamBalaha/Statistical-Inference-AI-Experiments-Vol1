import numpy as np


def CalculateCoefficientOfDispersionManually(observations):
  # Convert observations to numpy array.
  data = np.asarray(observations)
  # Compute median as robust central value.
  medianValue = np.median(data)
  # Handle zero median edge case.
  if (medianValue == 0):
    codValue = float("nan")
    isValid = False
  else:
    # Compute mean absolute deviation about median.
    madMedian = np.mean(np.abs(data - medianValue))
    # Compute coefficient of dispersion.
    codValue = (madMedian / medianValue) * 100.0
    isValid = True
  # Return the calculation details.
  return {
    "Median"                 : medianValue,
    "MADaboutMedian"         : np.mean(np.abs(data - medianValue)),
    "CoefficientOfDispersion": codValue,
    "IsValid"                : isValid
  }


# Define example proportion-based observations (e.g., F1 scores).
f1Scores = [0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84]

# Calculate COD.
codResult = CalculateCoefficientOfDispersionManually(f1Scores)

# Print results.
print("Coefficient of Dispersion:")
print("- Median:", round(codResult["Median"], 4))
print("- MAD about Median:", round(codResult["MADaboutMedian"], 4))
print("- COD:", round(codResult["CoefficientOfDispersion"], 2), "%")
print("- Valid:", codResult["IsValid"])

# Compare with Coefficient of Variation.
meanValue = np.mean(f1Scores)
stdValue = np.std(f1Scores, ddof=1)
covValue = (
  (stdValue / meanValue) * 100.0
  if (meanValue != 0) else float("nan")
)
print("Coefficient of Variation:", round(covValue, 2), "%")
print(
  "COD vs CoV Difference:",
  round(codResult["CoefficientOfDispersion"] - covValue, 2),
  "percentage points",
)
