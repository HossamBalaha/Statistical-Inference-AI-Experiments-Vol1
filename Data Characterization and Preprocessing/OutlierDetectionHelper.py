import numpy as np
from scipy import stats
from sklearn.neighbors import LocalOutlierFactor

from DescriptiveStatisticsHelper import *


class OutlierDetectionHelper(object):
  """
  Helper class for outlier detection methods.
   - Z-Score: Detects outliers based on standard deviations from the mean.
   - Modified Z-Score: Uses median and MAD for robust outlier detection.
   - IQR: Identifies outliers using interquartile range fences.
   - Grubbs' Test: Statistical test for identifying a single outlier.
   - Dixon's Q Test: Non-parametric test for small samples to detect outliers.
   - LOF: Local Outlier Factor for multivariate outlier detection.
   - Robust Scale: Scales data using median and IQR for outlier resistance.
   - Standardization: Z-score scaling to mean=0 and std=1.
   - Min-Max Scaling: Scales data to a specified range (default [0, 1]).
   Each method returns a dictionary with relevant statistics and results.
   Designed for use in data preprocessing and characterization workflows.
  """

  dsh = DescriptiveStatisticsHelper()

  def ZScoreMethod(
    self, data, threshold=3.0, axis=None
  ):
    """Detect outliers using Z-score method."""
    data = np.asarray(data)
    zScores = stats.zscore(data, axis=axis, ddof=1)
    outliers = data[np.abs(zScores) > threshold]
    results = {
      "Method"      : "Z-Score",
      "Threshold"   : threshold,
      "Mean"        : self.dsh.ArithmeticMean(data, axis),
      "Std"         : self.dsh.StandardDeviation(data, axis, ddof=1),
      "ZScores"     : outliers.tolist(),
      "TotalSample" : len(data) if (axis is None) else data.shape[axis],
      "OutlierCount": len(outliers),
      "Outliers"    : outliers.tolist(),
      "Outlier%"    : len(outliers) / len(data) * 100,
    }
    return results

  def ModifiedZScoreMethod(self, data, threshold=3.5, axis=None):
    """Detect outliers using modified Z-score (MAD-based) method."""
    data = np.asarray(data)
    median = self.dsh.Median(data, axis)
    mad = self.dsh.Median(np.abs(data - median), axis)
    if (mad != 0):
      modifiedZScores = 0.6745 * (data - median) / mad
    else:
      modifiedZScores = np.zeros_like(data)
    outliers = data[np.abs(modifiedZScores) > threshold]

    results = {
      "Method"      : "Modified Z-Score",
      "Threshold"   : threshold,
      "Median"      : median,
      "MAD"         : mad,
      "ModZScores"  : modifiedZScores.round(5).tolist(),
      "Outliers"    : outliers.tolist(),
      "OutlierCount": len(outliers),
      "TotalSample" : len(data) if (axis is None) else data.shape[axis],
      "Outlier%"    : len(outliers) / len(data) * 100,
    }
    return results

  def IQRMethod(self, data, multiplier=1.5, axis=None):
    """Detect outliers using IQR fence method."""
    data = np.asarray(data)
    percentiles = self.dsh.Percentiles(
      data, percentiles=[25, 75], axis=axis
    )
    q1, q3 = percentiles[0], percentiles[1]
    iqr = q3 - q1
    lowerFence = q1 - multiplier * iqr
    upperFence = q3 + multiplier * iqr
    outliers = data[(data < lowerFence) | (data > upperFence)]

    results = {
      "Method"      : "IQR",
      "Multiplier"  : multiplier,
      "Q1"          : q1,
      "Q3"          : q3,
      "IQR"         : iqr,
      "LowerFence"  : lowerFence,
      "UpperFence"  : upperFence,
      "Outliers"    : outliers.tolist(),
      "OutlierCount": len(outliers),
      "TotalSample" : len(data) if (axis is None) else data.shape[axis],
      "Outlier%"    : len(outliers) / len(data) * 100,
    }
    return results

  def GrubbsTest(self, data, alpha=0.05):
    """
    Perform Grubbs' test for a single outlier (two-sided).
    Returns a dictionary with statistic, critical value and conclusion.
    """
    arr = np.asarray(data)
    n = arr.size
    meanValue = np.mean(arr)
    stdValue = np.std(arr, ddof=1)
    deviations = np.abs(arr - meanValue)
    G = np.max(deviations) / stdValue if stdValue > 0 else 0.0
    outlierIdx = int(np.argmax(deviations))
    suspectedOutlier = float(arr[outlierIdx])
    tCrit = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    Gcrit = (
      ((n - 1) / np.sqrt(n)) *
      np.sqrt(tCrit ** 2 / (n - 2 + tCrit ** 2))
    )
    return {
      "SampleSize"      : int(n),
      "Mean"            : float(meanValue),
      "Std"             : float(stdValue),
      "GrubbsStatistic" : float(G),
      "CriticalValue"   : float(Gcrit),
      "Alpha"           : float(alpha),
      "SuspectedOutlier": suspectedOutlier,
      "OutlierIndex"    : outlierIdx,
      "RejectNull"      : bool(G > Gcrit),
      "Conclusion"      : (
        "Outlier detected"
        if (G > Gcrit) else "No outlier detected"
      )
    }

  def DixonsQTest(self, data, alpha=0.05):
    """
    Perform Dixon's Q test for small samples (3 <= n <= 30).
    Returns statistic, critical value (alpha=0.05 table) and conclusion.
    """
    arr = np.asarray(data)
    n = arr.size
    if (n < 3 or n > 30):
      raise ValueError("Dixon's Q test requires 3 <= n <= 30")
    sortedData = np.sort(arr)
    dataRange = sortedData[-1] - sortedData[0]
    Qlow = (
      (sortedData[1] - sortedData[0]) /
      dataRange if (dataRange > 0) else 0.0
    )
    Qhigh = (
      (sortedData[-1] - sortedData[-2]) /
      dataRange if (dataRange > 0) else 0.0
    )
    Q = float(max(Qlow, Qhigh))
    suspectedOutlier = (
      float(sortedData[0] if (Q == Qlow) else sortedData[-1])
    )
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
    return {
      "SampleSize"      : int(n),
      "QStatistic"      : Q,
      "CriticalValue"   : float(Qcrit),
      "Alpha"           : float(alpha),
      "SuspectedOutlier": suspectedOutlier,
      "RejectNull"      : bool(Q > Qcrit),
      "Conclusion"      : (
        "Outlier detected"
        if (Q > Qcrit) else "No outlier detected"
      )
    }

  def LOFDetect(
    self, data, nNeighbors=20,
    contamination=0.1
  ):
    """
    Detect multivariate outliers using Local Outlier Factor (scikit-learn).
    Returns LOF scores, outlier labels and indices.
    """

    arr = np.asarray(data)
    if (arr.ndim == 1):
      X = arr.reshape(-1, 1)
    else:
      X = arr
    lof = LocalOutlierFactor(
      n_neighbors=nNeighbors,
      contamination=contamination,
      novelty=False
    )
    labels = lof.fit_predict(X)
    lofScores = -lof.negative_outlier_factor_
    outlierMask = labels == -1
    outlierIndices = np.where(outlierMask)[0]
    return {
      "LOFScores"     : lofScores.tolist(),
      "OutlierLabels" : labels.tolist(),
      "OutlierIndices": outlierIndices.tolist(),
      "OutlierCount"  : int(np.sum(outlierMask)),
      "Contamination" : contamination,
      "nNeighbors"    : int(nNeighbors)
    }

  def RobustScale(self, data):
    """Apply robust scaling using median and IQR: (x - median) / IQR."""
    arr = np.asarray(data)
    medianValue = np.median(arr)
    q1 = np.percentile(arr, 25)
    q3 = np.percentile(arr, 75)
    iqrValue = q3 - q1
    if (iqrValue > 0):
      scaledData = (arr - medianValue) / iqrValue
    else:
      scaledData = np.zeros_like(arr)
    return scaledData

  def Standardization(self, data):
    """Apply standardization (Z-score scaling): (x - mean) / std."""
    arr = np.asarray(data)
    meanValue = np.mean(arr)
    stdValue = np.std(arr, ddof=1)
    if (stdValue > 0):
      standardizedData = (arr - meanValue) / stdValue
    else:
      standardizedData = np.zeros_like(arr)
    return standardizedData

  def MinMaxScaling(self, data, featureRange=(0, 1)):
    """Apply Min-Max scaling to a specified feature range."""
    arr = np.asarray(data)
    minVal = np.min(arr)
    maxVal = np.max(arr)
    targetMin, targetMax = featureRange
    if (maxVal > minVal):
      scaledData = (
        (arr - minVal) / (maxVal - minVal) *
        (targetMax - targetMin) + targetMin
      )
    else:
      # Map constant features to midpoint of target range.
      scaledData = np.full_like(
        arr, (targetMin + targetMax) / 2.0, dtype=float
      )
    return scaledData


if __name__ == "__main__":
  # Create helper instance.
  obj = OutlierDetectionHelper()

  # Example data with outlier.
  data = [
    0.82, 0.85, 0.81, 0.84, 0.83,
    0.90, 0.79, 0.86, 0.80, 0.82,
    0.79, 0.86, 0.80, 0.82, 0.50,
  ]

  # Try individual methods.
  zScoreResults = obj.ZScoreMethod(data)
  iqrResults = obj.IQRMethod(data)
  modifiedZScoreResults = obj.ModifiedZScoreMethod(data)
  # Print outlier detection results.
  print("Z-Score Method Results:")
  for key, value in zScoreResults.items():
    print(f"- {key}: {value}")
  print("\nIQR Method Results:")
  for key, value in iqrResults.items():
    print(f"- {key}: {value}")
  print("\nModified Z-Score Method Results:")
  for key, value in modifiedZScoreResults.items():
    print(f"- {key}: {value}")
  print("\nStandardization (Z-score) of data:")
  standardizedData = obj.Standardization(data)
  print(standardizedData.round(5).tolist())
  print("\nMin-Max Scaling of data to [0, 1]:")
  minMaxScaledData = obj.MinMaxScaling(data, featureRange=(0, 1))
  print(minMaxScaledData.round(5).tolist())

  # Test Grubbs' test.
  grubbsResult = obj.GrubbsTest(data)
  print("\nGrubbs Test Result:")
  for key, value in grubbsResult.items():
    print(f"- {key}: {value}")

  # Test Dixon's Q test.
  dixonsResult = obj.DixonsQTest(data)
  print("\nDixons Q Test Result:")
  for key, value in dixonsResult.items():
    print(f"- {key}: {value}")

  # Test LOF detection.
  lofResult = obj.LOFDetect(data, nNeighbors=3, contamination=0.2)
  print("\nLOF Detection Result:")
  for key, value in lofResult.items():
    print(f"- {key}: {value}")
