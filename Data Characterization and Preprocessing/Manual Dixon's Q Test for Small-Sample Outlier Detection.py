def CalculateDixonsQTestManually(observations, alpha=0.05):
  import numpy as np
  data = np.asarray(observations)  # Convert and sort observations.
  n = len(data)
  if (n < 3 or n > 30):
    raise ValueError("Dixon's Q test requires 3 <= n <= 30")
  # Only alpha=0.05 critical values are tabulated here.
  if (alpha != 0.05):
    raise ValueError("Only alpha=0.05 is supported by the embedded table")
  sortedData = np.sort(data)
  dataRange = sortedData[-1] - sortedData[0]  # Compute range.
  # Compute Q for low and high suspected outliers.
  Qlow = (
    (sortedData[1] - sortedData[0]) / dataRange
    if (dataRange > 0) else 0
  )
  Qhigh = (
    (sortedData[-1] - sortedData[-2]) / dataRange
    if (dataRange > 0) else 0
  )
  # Select the larger Q as test statistic.
  Q = max(Qlow, Qhigh)
  suspectedOutlier = sortedData[0] if (Q == Qlow) else sortedData[-1]
  # Critical values table (alpha=0.05) for n=3..30.
  QcritTable = {
    3 : 0.970, 4: 0.829, 5: 0.710, 6: 0.628, 7: 0.569,
    8 : 0.524, 9: 0.492, 10: 0.464, 11: 0.440, 12: 0.421,
    13: 0.404, 14: 0.392, 15: 0.381, 16: 0.371, 17: 0.362,
    18: 0.354, 19: 0.347, 20: 0.341, 21: 0.335, 22: 0.330,
    23: 0.325, 24: 0.321, 25: 0.317, 26: 0.313, 27: 0.309,
    28: 0.306, 29: 0.303, 30: 0.300
  }
  Qcrit = QcritTable.get(n, None)
  if (Qcrit is None):
    raise ValueError(f"Critical value not available for n={n}")
  # Return results.
  return {
    "SampleSize"      : n,
    "QStatistic"      : Q,
    "CriticalValue"   : Qcrit,
    "Alpha"           : alpha,
    "SuspectedOutlier": suspectedOutlier,
    "RejectNull"      : Q > Qcrit,
    "Conclusion"      : (
      "Outlier detected"
      if (Q > Qcrit) else "No outlier detected"
    )
  }


# Example with small sample containing outlier.
smallSample = [
  0.82, 0.85, 0.81, 0.84,
  0.83, 0.79, 0.86, 0.50
]

# Run Dixon's Q test.
result = CalculateDixonsQTestManually(smallSample, alpha=0.05)

# Print results.
print("Dixons Q Test Results:")
print("- Sample Size:", result["SampleSize"])
print("- Q Statistic: {:.4f}".format(result["QStatistic"]))
print("- Critical Value (QCrit): {:.4f}".format(result["CriticalValue"]))
print("- Suspected Outlier: {:.4f}".format(result["SuspectedOutlier"]))
print("- Conclusion:", result["Conclusion"])
