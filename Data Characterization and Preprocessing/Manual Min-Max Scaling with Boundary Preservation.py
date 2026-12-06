import numpy as np
from sklearn.preprocessing import MinMaxScaler


def ApplyMinMaxScalingManually(
  observations, featureRange=(0, 1)
):
  # Convert observations to numpy array for vectorized operations.
  data = np.asarray(observations)
  # Compute dataset boundaries.
  minValue = np.min(data)  # Minimum value in the dataset.
  maxValue = np.max(data)  # Maximum value in the dataset.
  dataRange = maxValue - minValue  # Compute the range.
  # Initialize results dictionary for transparency.
  results = {}
  results["OriginalMin"] = minValue
  results["OriginalMax"] = maxValue
  results["OriginalRange"] = dataRange
  # Handle constant-valued features to avoid division by zero.
  if (dataRange == 0):
    # All values are identical; map to midpoint of target range.
    targetMin, targetMax = featureRange
    scaledData = np.full_like(
      data, (targetMin + targetMax) / 2.0,
      dtype=float
    )
    results["Warning"] = "Constant feature: all values mapped to midpoint"
  else:
    # Apply Min-Max transformation: shift then scale.
    # Step 1: Center data by subtracting minimum.
    centeredData = data - minValue
    # Step 2: Scale to unit range [0, 1].
    unitScaled = centeredData / dataRange
    # Step 3: Rescale to target range if different from [0, 1].
    targetMin, targetMax = featureRange
    scaledData = unitScaled * (targetMax - targetMin) + targetMin
    results["Warning"] = None
  # Store scaled output.
  results["ScaledData"] = scaledData.tolist()
  results["TargetRange"] = featureRange
  # Verify boundaries are preserved.
  results["ScaledMin"] = np.min(scaledData)
  results["ScaledMax"] = np.max(scaledData)
  # Return comprehensive results for inspection.
  return results


# Define example accuracy observations.
exampleObservations = [0.79, 0.82, 0.84, 0.86, 0.95]
# Apply Min-Max scaling manually.
scalingResult = ApplyMinMaxScalingManually(exampleObservations)
# Print the manual scaling results.
print("Min-Max Scaling Results:")
print("- Original Min: {:.4f}".format(scalingResult["OriginalMin"]))
print("- Original Max: {:.4f}".format(scalingResult["OriginalMax"]))
print("- Original Range: {:.4f}".format(scalingResult["OriginalRange"]))
print("- Scaled Values: {}".format([
  round(x, 4) for x in scalingResult["ScaledData"]
]))
print("- Scaled Min: {:.4f}".format(scalingResult["ScaledMin"]))
print("- Scaled Max: {:.4f}".format(scalingResult["ScaledMax"]))
print("- Warning: {}".format(scalingResult["Warning"]))

# Verify using scikit-learn.
scaler = MinMaxScaler(feature_range=(0, 1))
# Reshape for sklearn compatibility (n_samples, n_features).
sklearnScaled = scaler.fit_transform(
  np.array(exampleObservations).reshape(-1, 1)
).flatten()
print("Scikit-learn Verification:")
print("- Scaled Values: {}".format([
  round(x, 4) for x in sklearnScaled
]))
print("- Match: {}".format(all(
  abs(scalingResult["ScaledData"][i] - sklearnScaled[i]) < 1e-10
  for i in range(len(exampleObservations))
)))
