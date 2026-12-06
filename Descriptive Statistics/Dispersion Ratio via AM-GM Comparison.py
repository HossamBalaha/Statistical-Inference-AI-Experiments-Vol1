def CalculateDispersionRatioManually(observations):
  # Import the required modules.
  import numpy as np
  from scipy.stats import gmean
  # Check for non-positive values.
  hasNonPositive = any(x <= 0 for x in observations)
  isValid = not hasNonPositive  # Store the validity flag.
  # Calculate the arithmetic mean.
  arithmeticMeanValue = np.mean(observations)
  # Calculate the geometric mean.
  if (isValid):
    # Compute the geometric mean.
    geometricMeanValue = gmean(observations)
  else:
    # Set to NaN for invalid data.
    geometricMeanValue = float("nan")
  # Calculate the dispersion ratio.
  if (isValid and geometricMeanValue > 0):
    # Compute the ratio.
    dispersionRatioValue = arithmeticMeanValue / geometricMeanValue
  else:
    # Set to NaN for invalid data.
    dispersionRatioValue = float("nan")
  # Return the calculation details.
  return {
    "IsValid"        : isValid,
    "ArithmeticMean" : arithmeticMeanValue,
    "GeometricMean"  : geometricMeanValue,
    "DispersionRatio": dispersionRatioValue
  }


# Define the example observations.
lowDispersionObservations = [0.82, 0.83, 0.82, 0.83, 0.82]
highDispersionObservations = [0.70, 0.90, 0.75, 0.88, 0.77]

# Calculate the dispersion ratio for low dispersion.
results = CalculateDispersionRatioManually(lowDispersionObservations)
# Print the low dispersion results.
print("Low Dispersion Data:")
print("- Arithmetic Mean:", round(results["ArithmeticMean"], 6))
print("- Geometric Mean:", round(results["GeometricMean"], 6))
print("- Dispersion Ratio:", round(results["DispersionRatio"], 6))
print("- Valid:", results["IsValid"])

# Calculate the dispersion ratio for high dispersion.
results = CalculateDispersionRatioManually(highDispersionObservations)
# Print the high dispersion results.
print("\nHigh Dispersion Data:")
print("- Arithmetic Mean:", round(results["ArithmeticMean"], 6))
print("- Geometric Mean:", round(results["GeometricMean"], 6))
print("- Dispersion Ratio:", round(results["DispersionRatio"], 6))
print("- Valid:", results["IsValid"])
