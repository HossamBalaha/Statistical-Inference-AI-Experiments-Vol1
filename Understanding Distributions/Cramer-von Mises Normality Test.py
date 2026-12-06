def CalculateCramerVonMisesManually(observations):
  # Import the required module.
  import numpy as np
  from scipy import stats

  # Sort observations.
  sortedData = np.sort(observations)
  n = len(sortedData)

  # Compute theoretical CDF values under normality.
  meanVal = np.mean(sortedData)
  stdVal = np.std(sortedData, ddof=1)
  theoreticalCDF = stats.norm.cdf(
    sortedData, loc=meanVal, scale=stdVal
  )

  # Compute ranks.
  ranks = np.arange(1, n + 1)

  # Compute the first term of the Cramer-von Mises statistic.
  term1 = np.sum((theoreticalCDF - (2 * ranks - 1) / (2 * n)) ** 2)
  # Compute the second term of the Cramer-von Mises statistic.
  term2 = 1 / (12 * n)
  # Calculate the final test statistic by summing the terms.
  wmSquared = term1 + term2
  # Compute the p-value using scipy for verification.
  cvmRes = stats.cramervonmises(sortedData, "norm", args=(meanVal, stdVal))
  # Extract the test statistic from the result object.
  wmStatistic = cvmRes.statistic
  # Extract the p-value from the result object.
  wmPValue = cvmRes.pvalue
  # Return the formatted results dictionary.
  return {
    "Statistic": wmSquared,
    "PValue"   : wmPValue,
    "IsNormal" : wmPValue > 0.05
  }


# Example usage.
exampleData = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]
cvmResult = CalculateCramerVonMisesManually(exampleData)

print("Cramer-von Mises Test Results:")
print("- Statistic W2:", round(cvmResult["Statistic"], 4))
print("- P-Value:", round(cvmResult["PValue"], 4))
print("- Is Normal:", cvmResult["IsNormal"])
