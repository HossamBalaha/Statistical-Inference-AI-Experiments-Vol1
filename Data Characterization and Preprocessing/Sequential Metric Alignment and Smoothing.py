def PreprocessSequentialMetrics(
  epochMetrics,
  targetLength,
  smoothingWindow=3,
  polyOrder=1
):
  # Import the required modules.
  import numpy as np
  from scipy.signal import savgol_filter
  # Convert to numpy array.
  metrics = np.asarray(epochMetrics)
  originalLength = len(metrics)
  # Align sequence to target length via linear interpolation.
  originalIndices = np.arange(originalLength)
  targetIndices = np.linspace(0, originalLength - 1, targetLength)
  alignedMetrics = np.interp(targetIndices, originalIndices, metrics)
  # Apply Savitzky-Golay smoothing if window is valid.
  if (smoothingWindow >= polyOrder + 2 and smoothingWindow % 2 == 1):
    smoothedMetrics = savgol_filter(
      alignedMetrics, smoothingWindow, polyOrder
    )
  else:
    smoothedMetrics = alignedMetrics
  # Return processed results.
  return {
    "OriginalLength" : originalLength,
    "AlignedLength"  : targetLength,
    "AlignedMetrics" : alignedMetrics,
    "SmoothedMetrics": smoothedMetrics,
    "SmoothingWindow": smoothingWindow
  }


# Define example noisy accuracy curve across 15 epochs.
noisyAccuracy = [
  0.45, 0.52, 0.48, 0.61, 0.55, 0.72, 0.68, 0.79, 0.75,
  0.84, 0.81, 0.88, 0.85, 0.91, 0.89
]

# Preprocess to 10 aligned epochs with smoothing.
preprocessResult = PreprocessSequentialMetrics(
  noisyAccuracy, targetLength=10, smoothingWindow=3
)
print("Sequential Preprocessing Results:")
print("- Original Length: {}".format(preprocessResult["OriginalLength"]))
print("- Aligned Length: {}".format(preprocessResult["AlignedLength"]))
print("- Smoothed Metrics (first 5): {}".format([
  round(x, 4) for x in preprocessResult["SmoothedMetrics"][:5]
]))
