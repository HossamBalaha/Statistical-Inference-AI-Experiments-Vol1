def CalculateCoefficientOfVariationManually(observations):
  # Import the required module.
  import numpy as np
  meanValue = np.mean(observations)  # Calculate the mean.
  # Calculate the standard deviation with ddof=1.
  stdValue = np.std(observations, ddof=1)
  # Check if mean is non-zero.
  if (meanValue != 0):
    cvValue = stdValue / meanValue  # Calculate the CoV.
    cvPercentage = cvValue * 100.0  # Calculate the CoV as percentage.
    isValid = True  # Set validity flag.
  else:
    cvValue = float("nan")  # Set CoV to NaN.
    cvPercentage = float("nan")  # Set CoV percentage to NaN.
    isValid = False  # Set validity flag.
  # Return the calculation details.
  return {
    "Mean"                  : meanValue,
    "StandardDeviation"     : stdValue,
    "CoefficientOfVariation": cvValue,
    "CVPercentage"          : cvPercentage,
    "IsValid"               : isValid
  }


# Define the example observations.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]

# Calculate the coefficient of variation manually.
cvResult = CalculateCoefficientOfVariationManually(exampleObservations)
# Print the CoV results.
print("Mean:", round(cvResult["Mean"], 4))
print("Standard Deviation:", round(cvResult["StandardDeviation"], 4))
print("CoV:", round(cvResult["CoefficientOfVariation"], 4))
print("CoV as Percentage:", round(cvResult["CVPercentage"], 2), "%")
print("Valid:", cvResult["IsValid"])

# Compare across different methods.
methodAObservations = [0.82, 0.85, 0.81, 0.84, 0.83]
methodBObservations = [0.72, 0.75, 0.71, 0.74, 0.73]
cvA = CalculateCoefficientOfVariationManually(methodAObservations)
cvB = CalculateCoefficientOfVariationManually(methodBObservations)
print(
  "\nMethod A CoV:", round(cvA["CVPercentage"], 2),
  "% (Mean:", str(round(cvA["Mean"], 4)) + ")"
)
print(
  "Method B CoV:", round(cvB["CVPercentage"], 2),
  "% (Mean:", str(round(cvB["Mean"], 4)) + ")"
)
print(
  "More Variable (relative):",
  "Method A"
  if (cvA["CoefficientOfVariation"] > cvB["CoefficientOfVariation"])
  else "Method B"
)
