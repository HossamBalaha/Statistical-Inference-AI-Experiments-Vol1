import numpy as np
from scipy import stats


# Unified interface for computing descriptive statistics on arrays.
class DescriptiveStatisticsHelper(object):
  # Compute arithmetic mean along specified axis.
  def ArithmeticMean(self, data, axis=None, keepdims=False):
    # Return mean using NumPy.
    return np.mean(data, axis=axis, keepdims=keepdims)

  # Compute weighted mean along specified axis with optional weights.
  def WeightedMean(self, data, weights=None, axis=None, keepdims=False):
    # Return weighted mean using NumPy.
    return np.average(data, weights=weights, axis=axis, keepdims=keepdims)

  # Compute median along specified axis.
  def Median(self, data, axis=None, keepdims=False):
    # Return median using NumPy.
    return np.median(data, axis=axis, keepdims=keepdims)

  # Compute mode using bincount for integer data and SciPy for continuous.
  def Mode(self, data, axis=None):
    # Convert input to array for checks.
    arr = np.asarray(data)
    # Use bincount for integer-valued data.
    if (np.all(arr == arr.astype(int))):
      # Return index of max bincount as mode.
      return np.argmax(np.bincount(arr.astype(int).flatten()))
    # Otherwise use SciPy's mode implementation.
    result = stats.mode(arr, axis=axis, keepdims=False)
    # Return mode attribute when available.
    return result.mode if (hasattr(result, "mode")) else result[0]

  # Estimate the mode of a 1-D sample via Gaussian KDE on a dense grid.
  def EstimateModeViaKDE(self, data, bandwidth=None, gridPoints=1000):
    # Flatten input to 1-D array for KDE.
    arr = np.ravel(np.asarray(data))
    # Return None-like results for empty input.
    if (arr.size == 0):
      return {
        "Bandwidth"   : None,
        "ModeEstimate": None,
        "EvalGrid"    : None,
        "KDEValues"   : None,
        "MaxDensity"  : None
      }
    # Compute bandwidth using Silverman's rule if not provided.
    if (bandwidth is None):
      # Estimate standard deviation robustly.
      stdValue = np.std(arr, ddof=1) if (arr.size > 1) else 0.0
      # Compute interquartile range for robust scale.
      iqrValue = np.percentile(arr, 75) - np.percentile(arr, 25)
      # Convert IQR to robust standard deviation estimate.
      robustStd = iqrValue / 1.349 if (iqrValue > 0) else stdValue
      # Compute Silverman bandwidth with fallback for small samples.
      bandwidth = (1.06 * min(stdValue, robustStd) * arr.size ** (-1 / 5) if (arr.size > 1) else 1.0)
    # Determine evaluation grid bounds.
    xMin, xMax = np.min(arr), np.max(arr)
    # Create evaluation grid for KDE.
    evalGrid = np.linspace(xMin, xMax, gridPoints)
    # Vectorized KDE evaluation using Gaussian kernel.
    diffs = (evalGrid[:, np.newaxis] - arr[np.newaxis, :]) / bandwidth
    # Sum kernel contributions across sample points.
    kdeValues = np.sum(np.exp(-0.5 * diffs ** 2), axis=1)
    # Normalize KDE values to form a density estimate.
    kdeValues = kdeValues / (arr.size * bandwidth * np.sqrt(2 * np.pi))
    # Locate index of maximum density on the grid.
    modeIdx = int(np.argmax(kdeValues))
    # Convert grid point at mode index to float.
    modeEstimate = float(evalGrid[modeIdx])
    return {
      "Bandwidth"   : float(bandwidth),
      "ModeEstimate": modeEstimate,
      "EvalGrid"    : evalGrid,
      "KDEValues"   : kdeValues,
      "MaxDensity"  : float(kdeValues[modeIdx])
    }

  # Compute geometric mean, returning NaN for non-positive values.
  def GeometricMean(self, data, axis=None, keepdims=False):
    # Convert to array for checks.
    arr = np.asarray(data)
    # Return NaN when any value is non-positive.
    if (np.any(arr <= 0)):
      # Return NaN for invalid geometric mean.
      return np.nan
    # Return geometric mean using SciPy.
    return stats.gmean(arr, axis=axis, keepdims=keepdims)

  # Compute harmonic mean, returning NaN for non-positive values.
  def HarmonicMean(self, data, axis=None, keepdims=False):
    # Convert to array for checks.
    arr = np.asarray(data)
    # Return NaN when any value is non-positive.
    if (np.any(arr <= 0)):
      # Return NaN for invalid harmonic mean.
      return np.nan
    # Return harmonic mean using SciPy.
    return stats.hmean(arr, axis=axis, keepdims=keepdims)

  # Compute the geometric median (Weiszfeld algorithm).
  def GeometricMedian(self, data, axis=None, maxIter=100, tol=1e-7):
    # Convert input to array.
    arr = np.asarray(data)
    # Move requested axis to the first axis when provided.
    if ((axis is not None) and (arr.ndim > 1)):
      # Reorder axes so that observations are rows.
      arr = np.moveaxis(arr, axis, 0)
    # Handle 1-D input by reshaping to a column vector.
    if (arr.ndim == 1):
      pts = arr.reshape(-1, 1)
    # Handle 2-D input where rows are observations.
    elif (arr.ndim == 2):
      pts = arr
    # Reject higher-dimensional inputs.
    else:
      # Raise error for unsupported dimensionality.
      raise ValueError("GeometricMedian supports 1-D or 2-D input arrays.")

    # Initialize estimate as arithmetic mean of points.
    estimate = np.mean(pts, axis=0)
    # Iterate Weiszfeld updates until convergence or max iterations.
    for iteration in range(maxIter):
      # Compute distances from estimate to each point.
      distances = np.linalg.norm(pts - estimate, axis=1)
      # Avoid division by zero by enforcing a minimum tolerance.
      distances = np.maximum(distances, tol)
      # Compute weights as inverse distances.
      weights = 1.0 / distances
      # Compute weighted average to form new estimate.
      newEstimate = (
        np.sum(weights[:, np.newaxis] * pts, axis=0) /
        np.sum(weights)
      )
      # Check convergence of the estimate.
      if (np.linalg.norm(newEstimate - estimate) < tol):
        # Update estimate and break when converged.
        estimate = newEstimate
        break
      # Update estimate for next iteration.
      estimate = newEstimate

    # Return scalar for 1-D inputs, otherwise return 1-D ndarray.
    if (estimate.size == 1):
      # Return scalar float when single value.
      return float(estimate)
    # Return vector estimate for multi-dimensional case.
    return estimate

  # Compute minimum value.
  def Min(self, data, axis=None, keepdims=False):
    # Return minimum using NumPy.
    return np.min(data, axis=axis, keepdims=keepdims)

  # Compute maximum value.
  def Max(self, data, axis=None, keepdims=False):
    # Return maximum using NumPy.
    return np.max(data, axis=axis, keepdims=keepdims)

  # Compute range (max - min).
  def Range(self, data, axis=None, keepdims=False):
    # Compute maximum value.
    maxVal = np.max(data, axis=axis, keepdims=keepdims)
    # Compute minimum value.
    minVal = np.min(data, axis=axis, keepdims=keepdims)
    # Return range.
    return maxVal - minVal

  # Compute single percentile value.
  def Percentile(self, data, percentile, axis=None, keepdims=False):
    # Return requested percentile using NumPy.
    return np.percentile(data, percentile, axis=axis, keepdims=keepdims)

  # Compute multiple percentile values simultaneously.
  def Percentiles(
    self, data, percentiles=[25, 50, 75], axis=None, keepdims=False
  ):
    # Return percentiles using NumPy.
    return np.percentile(data, percentiles, axis=axis, keepdims=keepdims)

  # Compute the interpercentile range Q_p2 - Q_p1.
  def InterpercentileRange(
    self, data, p1=25, p2=75, axis=None, keepdims=False
  ):
    # Compute lower percentile.
    q1 = np.percentile(data, p1, axis=axis, keepdims=keepdims)
    # Compute upper percentile.
    q2 = np.percentile(data, p2, axis=axis, keepdims=keepdims)
    # Return interpercentile range.
    return q2 - q1

  # Compute interquartile range (Q3 - Q1).
  def IQR(self, data, axis=None, keepdims=False):
    # Compute third quartile.
    q3 = np.percentile(data, 75, axis=axis, keepdims=keepdims)
    # Compute first quartile.
    q1 = np.percentile(data, 25, axis=axis, keepdims=keepdims)
    # Return interquartile range.
    return q3 - q1

  # Compute variance with explicit degrees of freedom control.
  def Variance(self, data, axis=None, ddof=1, keepdims=False):
    # Return variance using NumPy.
    return np.var(data, axis=axis, ddof=ddof, keepdims=keepdims)

  # Compute standard deviation with explicit degrees of freedom control.
  def StandardDeviation(self, data, axis=None, ddof=1, keepdims=False):
    # Return standard deviation using NumPy.
    return np.std(data, axis=axis, ddof=ddof, keepdims=keepdims)

  # Compute mean absolute deviation about mean or median.
  def MeanAbsoluteDeviation(
    self, data, axis=None, useMedian=False, keepdims=False
  ):
    # Convert input to array.
    arr = np.asarray(data)
    # Compute central tendency as median when requested.
    if (useMedian):
      # Compute median with kept dimensions for broadcasting.
      central = np.median(arr, axis=axis, keepdims=True)
    # Otherwise compute central tendency as mean.
    else:
      # Compute mean with kept dimensions for broadcasting.
      central = np.mean(arr, axis=axis, keepdims=True)
    # Compute mean absolute deviation about the central value.
    mad = np.mean(np.abs(arr - central), axis=axis, keepdims=keepdims)
    # Return mean absolute deviation.
    return mad

  # Compute CoV (std / mean), returning NaN for zero mean.
  def CoefficientOfVariation(
    self, data, axis=None, ddof=1, keepdims=False
  ):
    # Compute mean using NumPy.
    meanVal = np.mean(data, axis=axis, keepdims=keepdims)
    # Compute standard deviation using NumPy.
    stdVal = np.std(data, axis=axis, ddof=ddof, keepdims=keepdims)
    # Return NaN when any mean element is zero.
    if (np.any(meanVal == 0)):
      # Return NaN to avoid division by zero.
      return np.nan
    # Return coefficient of variation.
    return stdVal / meanVal

  # Robust coefficient of dispersion: (MAD about median / median) * 100.
  def CoefficientOfDispersion(self, data, axis=None, keepdims=False):
    # Convert input to array.
    arr = np.asarray(data)
    # Compute median of the data.
    medianVal = np.median(arr, axis=axis, keepdims=keepdims)
    # Compute mean absolute deviation about the median.
    madMedian = np.mean(
      np.abs(arr - np.median(arr, axis=axis, keepdims=True)),
      axis=axis, keepdims=keepdims
    )
    # Avoid division by zero and invalid operations.
    with np.errstate(divide="ignore", invalid="ignore"):
      # Compute coefficient of dispersion as a percentage.
      cod = (madMedian / medianVal) * 100.0
      # Handle scalar non-finite results.
      if (np.isscalar(cod)):
        # Replace non-finite scalar with NaN.
        if (not np.isfinite(cod)):
          cod = float("nan")
      # Handle array results by replacing non-finite entries with NaN.
      else:
        cod = np.where(np.isfinite(cod), cod, np.nan)
    # Return coefficient of dispersion.
    return cod

  # Compute ratio of arithmetic mean to geometric mean.
  def DispersionRatio(self, data, axis=None, keepdims=False):
    # Compute arithmetic mean using NumPy.
    arithMean = np.mean(data, axis=axis, keepdims=keepdims)
    # Compute geometric mean using SciPy.
    geoMean = stats.gmean(data, axis=axis, keepdims=keepdims)
    # Return NaN for non-positive geometric means.
    if (np.any(geoMean <= 0)):
      # Return NaN for invalid dispersion ratio.
      return np.nan
    # Return dispersion ratio.
    return arithMean / geoMean

  # Compute Fisher skewness with optional bias correction.
  def Skewness(self, data, axis=None, bias=False, keepdims=False):
    # Return skewness using SciPy.
    return stats.skew(data, axis=axis, bias=bias, keepdims=keepdims)

  # Compute kurtosis (Fisher excess or Pearson raw).
  def Kurtosis(
    self, data, axis=None, fisher=True, bias=False, keepdims=False
  ):
    # Return kurtosis using SciPy.
    return stats.kurtosis(
      data, axis=axis, fisher=fisher, bias=bias, keepdims=keepdims
    )

  # Compute trimmed mean excluding specified proportion from tails.
  def TrimmedMean(self, data, proportion=0.1, axis=None, keepdims=False):
    # Compute trimmed mean using SciPy's trim_mean.
    return stats.trim_mean(data, proportion, axis=axis)

  # Compute Winsorized mean by capping extreme values.
  def WinsorizedMean(self, data, limits=0.1, axis=None, keepdims=False):
    # Apply Winsorization using SciPy's masked stats.
    winsorizedData = stats.mstats.winsorize(data, limits=limits, axis=axis)
    # Return mean of winsorized data.
    return np.mean(winsorizedData, axis=axis, keepdims=keepdims)
