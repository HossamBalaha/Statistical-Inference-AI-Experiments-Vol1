def BackTransformResults(transformedEstimate, transformedCI, method="log"):
  # Import the required module.
  import numpy as np
  # Extract lower and upper bounds from CI.
  lowerY, upperY = transformedCI
  results = {}  # Initialize results dictionary.
  results["Method"] = method
  results["TransformedEstimate"] = transformedEstimate
  results["TransformedCI"] = transformedCI
  # Apply back-transformation based on specified method.
  if (method == "log"):
    # Compute exponential back-transformation for estimate.
    est = np.exp(transformedEstimate)
    # Compute exponential back-transformation for bounds.
    lower = np.exp(lowerY)
    upper = np.exp(upperY)
    # Calculate standard error on transformed scale.
    seY = (upperY - lowerY) / (2 * 1.96)
    # Apply Delta Method to compute original scale SE.
    seX = est * seY
    # Store back-transformed results.
    results["BackTransformedEstimate"] = est
    results["BackTransformedCI"] = (lower, upper)
    results["DeltaMethodSE"] = seX
  elif (method == "sqrt"):
    # Compute square back-transformation for estimate.
    est = transformedEstimate ** 2
    # Compute square back-transformation for bounds.
    lower = lowerY ** 2
    upper = upperY ** 2
    # Calculate standard error on transformed scale.
    seY = (upperY - lowerY) / (2 * 1.96)
    # Apply Delta Method to compute original scale SE.
    seX = 2 * transformedEstimate * seY
    # Store back-transformed results.
    results["BackTransformedEstimate"] = est
    results["BackTransformedCI"] = (lower, upper)
    results["DeltaMethodSE"] = seX
  else:
    # Raise error for unsupported method.
    raise ValueError("Method must be log or sqrt.")
  return results  # Return results' dictionary.


# Define example log-transformed mean and 95% CI.
logMean = -0.186
logCI = (-0.250, -0.122)

# Back-transform results to original scale.
result = BackTransformResults(logMean, logCI, method="log")
print("Log-Scale to Original-Scale Back-Transformation:")
print("- Log Estimate:", round(result["TransformedEstimate"], 4))
print("- Log CI:", [round(x, 4) for x in result["TransformedCI"]])
print("- Original Estimate:", round(result["BackTransformedEstimate"], 4))
print("- Original CI (Asymmetric):", [
  round(x, 4) for x in result["BackTransformedCI"]
])
print("- Delta Method SE:", round(result["DeltaMethodSE"], 4))
