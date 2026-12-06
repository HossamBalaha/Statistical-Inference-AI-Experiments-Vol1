import numpy as np

from DescriptiveStatisticsHelper import DescriptiveStatisticsHelper


def GenerateStandardizedSummary(trialResults, systemName="Proposed System"):
  stats = DescriptiveStatisticsHelper()

  # Compute core statistics.
  n = len(trialResults)
  mean = stats.ArithmeticMean(trialResults)
  median = stats.Median(trialResults)
  std = stats.StandardDeviation(trialResults, ddof=1)
  iqr = stats.IQR(trialResults)
  cv = stats.CoefficientOfVariation(trialResults) * 100  # As percentage.
  skew = stats.Skewness(trialResults)
  kurt = stats.Kurtosis(trialResults, fisher=True)  # Excess kurtosis.

  # Compute robust alternatives.
  trimMean = stats.TrimmedMean(trialResults, proportion=0.1)
  winsorMean = stats.WinsorizedMean(trialResults, limits=0.1)

  # Compute geometric/harmonic if applicable.
  if (np.all(trialResults > 0)):
    geoMean = stats.GeometricMean(trialResults)
    harmMean = stats.HarmonicMean(trialResults)
  else:
    geoMean = np.nan
    harmMean = np.nan

  # Format for summary.
  summary = {
    "System"               : systemName,
    "Trials"               : n,
    "Mean (SD)"            : f"{mean:.3f} ({std:.3f})",
    "Median (IQR)"         : f"{median:.3f} ({iqr:.3f})",
    "CoV (%)"              : f"{cv:.2f}",
    "Skewness"             : f"{skew:.3f}",
    "Kurtosis (Excess)"    : f"{kurt:.3f}",
    "Trimmed Mean (10%)"   : f"{trimMean:.3f}",
    "Winsorized Mean (10%)": f"{winsorMean:.3f}",
    "Geometric Mean"       : (
      f"{geoMean:.3f}" if (not np.isnan(geoMean)) else "N/A"
    ),
    "Harmonic Mean"        : (
      f"{harmMean:.3f}" if (not np.isnan(harmMean)) else "N/A"
    )
  }
  return summary


# Generate and print summary for example data.
exampleResults = np.array([
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
])
summary = GenerateStandardizedSummary(exampleResults)

print("=== Standardized Summary ===")
for key, value in summary.items():
  print(f"{key}: {value}")
