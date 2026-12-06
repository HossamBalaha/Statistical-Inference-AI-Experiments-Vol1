def ApplyRobustScalingManually(observations):
  # Import the required module.
  import numpy as np
  # Convert to numpy array.
  data = np.asarray(observations)
  # Compute median and IQR.
  medianValue = np.median(data)
  q1 = np.percentile(data, 25)
  q3 = np.percentile(data, 75)
  iqrValue = q3 - q1
  # Apply robust scaling.
  if (iqrValue > 0):
    scaledData = (data - medianValue) / iqrValue
  else:
    scaledData = np.zeros_like(data)
  # Verify properties.
  scaledMedian = np.median(scaledData)
  scaledIQR = (
    np.percentile(scaledData, 75) -
    np.percentile(scaledData, 25)
  )
  # Return results.
  return {
    "OriginalMedian": medianValue,
    "OriginalIQR"   : iqrValue,
    "ScaledData"    : scaledData.tolist(),
    "ScaledMedian"  : scaledMedian,
    "ScaledIQR"     : scaledIQR
  }


# Example data with outlier.
exampleData = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.50
]

# Apply robust scaling.
result = ApplyRobustScalingManually(exampleData)

# Print results.
print("Robust Scaling Results:")
print("- Original Median: {:.4f}".format(result["OriginalMedian"]))
print("- Original IQR: {:.4f}".format(result["OriginalIQR"]))
print("- Scaled Values:", [round(x, 4) for x in result["ScaledData"]])
print("- Scaled Median: {:.10f}".format(result["ScaledMedian"]))
print("- Scaled IQR: {:.10f}".format(result["ScaledIQR"]))
