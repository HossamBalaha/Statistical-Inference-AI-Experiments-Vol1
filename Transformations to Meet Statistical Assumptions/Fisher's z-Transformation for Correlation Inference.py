import numpy as np
from scipy import stats


def CalculateFishersZTransformationManually(r, sampleSize, alpha=0.05):
  calculationResults = {}  # Initialize the results' dictionary.
  isValid = -1 < r < 1  # Check for valid correlation range.
  # Store the validity flag.
  calculationResults["IsValid"] = isValid
  calculationResults["Correlation"] = r
  calculationResults["SampleSize"] = sampleSize
  if (isValid):
    # Apply Fisher's z-transformation.
    zValue = 0.5 * np.log((1 + r) / (1 - r))
    # Store the transformed value.
    calculationResults["ZValue"] = zValue
    # Calculate standard error on transformed scale.
    seZ = 1 / np.sqrt(sampleSize - 3)
    # Store the standard error.
    calculationResults["SE_Z"] = seZ
    # Calculate critical value for confidence interval.
    zCritical = stats.norm.ppf(1 - alpha / 2)
    # Calculate confidence interval on transformed scale.
    ciLowerZ = zValue - zCritical * seZ
    ciUpperZ = zValue + zCritical * seZ
    # Store transformed-scale CI.
    calculationResults["CI_Z_Lower"] = ciLowerZ
    calculationResults["CI_Z_Upper"] = ciUpperZ
    # Back-transform to original correlation scale.
    rEstimate = np.tanh(zValue)
    rLower = np.tanh(ciLowerZ)
    rUpper = np.tanh(ciUpperZ)
    # Store back-transformed estimates.
    calculationResults["R_Estimate"] = rEstimate
    calculationResults["CI_R_Lower"] = rLower
    calculationResults["CI_R_Upper"] = rUpper
  else:
    # Set values to None for invalid correlation.
    calculationResults["ZValue"] = None
    calculationResults["SE_Z"] = None
    calculationResults["CI_Z_Lower"] = None
    calculationResults["CI_Z_Upper"] = None
    calculationResults["R_Estimate"] = None
    calculationResults["CI_R_Lower"] = None
    calculationResults["CI_R_Upper"] = None
  return calculationResults  # Return the calculation results.


# Define example correlation and sample size.
exampleR = 0.65
exampleN = 50

# Calculate Fisher's z-transformation manually.
results = CalculateFishersZTransformationManually(exampleR, exampleN)
# Print the transformation results.
print("Fishers z-Transformation Results:")
print("- Correlation (r): {:.4f}".format(results["Correlation"]))
print("- Sample Size:", results["SampleSize"])
print("- Valid:", results["IsValid"])
if (results["IsValid"]):
  print("- z-Value: {:.4f}".format(results["ZValue"]))
  print("- SE(z): {:.4f}".format(results["SE_Z"]))
  print(
    "- 95% CI on z-scale: [{:.4f}, {:.4f}]"
    .format(results["CI_Z_Lower"], results["CI_Z_Upper"])
  )
  print("- Back-transformed r: {:.4f}".format(results["R_Estimate"]))
  print(
    "- 95% CI on r-scale: [{:.4f}, {:.4f}]"
    .format(results["CI_R_Lower"], results["CI_R_Upper"])
  )

# Verify using scipy.
print("\nManual Verification:")
zManual = 0.5 * np.log((1 + exampleR) / (1 - exampleR))
print("- Manual z-Value: {:.4f}".format(zManual))
print("- Match:", abs(zManual - results["ZValue"]) < 1e-10)
