def SafeLogTransform(data, strategy="auto", constant=None):
  # Import the required modules.
  import numpy as np
  from scipy.stats import yeojohnson
  dataArray = np.asarray(data)  # Convert data to numpy array.
  hasNegative = np.any(dataArray < 0)  # Check for negative values.
  hasZero = np.any(dataArray == 0)  # Check for zero values in data.
  # Initialize transformed array with zeros.
  transformedData = np.zeros_like(dataArray)
  # Determine strategy automatically if requested.
  if (strategy == "auto"):
    # Use Yeo-Johnson if negative values exist.
    if (hasNegative):
      strategy = "yeo-johnson"
    # Use constant addition if only zeros exist.
    elif (hasZero):
      strategy = "constant"
      constant = 1e-6
  # Apply transformation based on selected strategy.
  if (strategy == "yeo-johnson"):
    # Apply Yeo-Johnson for mixed sign data.
    transformedData, _ = yeojohnson(dataArray)
  elif (strategy == "constant"):
    # Add constant before applying log transformation.
    if (constant is None):
      # Find minimum positive value to set constant.
      positiveValues = dataArray[dataArray > 0]
      constant = (
        np.min(positiveValues) / 2
        if (len(positiveValues) > 0) else 1e-6
      )
    # Compute log of data plus constant.
    transformedData = np.log(dataArray + constant)
  elif (strategy == "reflection"):
    # Reflect negative data to positive domain.
    if (hasNegative):
      reflectionConstant = np.max(np.abs(dataArray)) + 1e-6
      transformedData = np.log(reflectionConstant - dataArray)
    else:
      # Raise error if reflection not applicable.
      raise ValueError("Reflection strategy requires negative values.")
  else:
    # Raise error for invalid strategy.
    raise ValueError(
      "Strategy must be auto, yeo-johnson, constant, or reflection."
    )
  # Return results dictionary with metadata.
  return {
    "Strategy"       : strategy,
    "Constant"       : constant if strategy == "constant" else None,
    "TransformedData": transformedData,
    "OriginalMin"    : np.min(dataArray),
    "OriginalMax"    : np.max(dataArray)
  }


# Define example loss values with zeros and negatives.
exampleLosses = [0.0, 0.12, -0.05, 0.85, 0.0, 0.34, -0.12]

# Apply safe log transform with automatic strategy selection.
logResult = SafeLogTransform(exampleLosses, strategy="auto")
# Print transformation results.
print("Safe Log Transformation Results:")
print("- Strategy:", logResult["Strategy"])
print("- Original Min:", logResult["OriginalMin"])
print("- Transformed Values:", [
  round(x, 4) for x in logResult["TransformedData"]
])
