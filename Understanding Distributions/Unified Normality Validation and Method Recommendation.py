import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors


def ValidateNormalityAndRecommendMethods(
  data,
  alphaLevel=0.05,
  effectSizeOfInterest=0.5,
):
  validation = {}  # Initialize the validation dictionary.
  validation["SampleSize"] = len(data)  # Store the sample size.
  validation["AlphaLevel"] = alphaLevel  # Store the alpha level.
  skewValue = stats.skew(data)  # Calculate the skewness.
  validation["Skewness"] = skewValue  # Store the skewness.
  kurtValue = stats.kurtosis(data, fisher=True)  # Calculate the kurtosis.
  validation["Kurtosis"] = kurtValue  # Store the kurtosis.

  # Perform Shapiro-Wilk test for normality.
  if (3 <= len(data) <= 5000):
    # Perform the Shapiro-Wilk test.
    shapiroStatistic, shapiroPValue = stats.shapiro(data)
    # Store the Shapiro-Wilk results.
    validation["ShapiroWilk"] = {
      "Statistic"   : shapiroStatistic,
      "PValue"      : shapiroPValue,
      "IsNormal"    : shapiroPValue > alphaLevel,
      "IsValid"     : True,
      "IsParametric": True,
    }
  else:
    # Store not applicable message.
    validation["ShapiroWilk"] = {
      "Statistic"   : "Not applicable (n < 3 or n > 5000)",
      "PValue"      : "Not applicable (n < 3 or n > 5000)",
      "IsNormal"    : "Not applicable (n < 3 or n > 5000)",
      "IsValid"     : False,
      "IsParametric": True,
    }

  # Perform D'Agostino's K-squared test for normality.
  if (len(data) >= 20):
    # Perform the normaltest.
    dagostinoStatistic, dagostinoPValue = stats.normaltest(data)
    # Store the D'Agostino results.
    validation["DAgostinoK2"] = {
      "Statistic"   : dagostinoStatistic,
      "PValue"      : dagostinoPValue,
      "IsNormal"    : dagostinoPValue > alphaLevel,
      "IsValid"     : True,
      "IsParametric": True,
    }
  else:
    # Store not applicable message.
    validation["DAgostinoK2"] = {
      "Statistic"   : "Not applicable (n < 20)",
      "PValue"      : "Not applicable (n < 20)",
      "IsNormal"    : "Not applicable (n < 20)",
      "IsValid"     : False,
      "IsParametric": True,
    }

  # Perform Jarque-Bera test for normality.
  if (len(data) >= 30):
    # Perform the Jarque-Bera test.
    jbStatistic, jbPValue = stats.jarque_bera(data)
    # Store the Jarque-Bera results.
    validation["JarqueBera"] = {
      "Statistic"   : jbStatistic,
      "PValue"      : jbPValue,
      "IsNormal"    : jbPValue > alphaLevel,
      "IsValid"     : True,
      "IsParametric": True,
    }
  else:
    # Store not applicable message.
    validation["JarqueBera"] = {
      "Statistic"   : "Not applicable (n < 30)",
      "PValue"      : "Not applicable (n < 30)",
      "IsNormal"    : "Not applicable (n < 30)",
      "IsValid"     : False,
      "IsParametric": True,
    }

  # Perform Anderson-Darling test for normality.
  adResult = stats.anderson(data, dist="norm")
  # Determine if the data is normal based on the critical values.
  isNormalAD = (
    # 5% significance level.
    adResult.statistic < adResult.critical_values[2]
  )
  # Store the Anderson-Darling results.
  validation["AndersonDarling"] = {
    "Statistic"         : adResult.statistic,
    "CriticalValues"    : adResult.critical_values,
    "SignificanceLevels": adResult.significance_level,
    "IsNormal"          : isNormalAD,
    "IsValid"           : True,
    "PValue"            : "Not applicable (AD does not provide a p-value)",
  }

  # Perform Kolmogorov-Smirnov test for normality.
  # Standardize the data.
  standardizedData = (data - np.mean(data)) / np.std(data, ddof=1)
  # Perform the Kolmogorov-Smirnov test.
  ksStatistic, ksPValue = stats.kstest(standardizedData, "norm")
  # Store the Kolmogorov-Smirnov results.
  validation["KolmogorovSmirnov"] = {
    "Statistic": ksStatistic,
    "PValue"   : ksPValue,
    "IsNormal" : ksPValue > alphaLevel,
    "IsValid"  : True,
  }

  # Perform Cramer-von Mises test for normality.
  sortedData = np.sort(data)
  meanVal = np.mean(sortedData)
  stdVal = np.std(sortedData, ddof=1)
  cvmRes = stats.cramervonmises(
    sortedData, "norm", args=(meanVal, stdVal)
  )
  # Store the Cramer-von Mises results.
  validation["CramerVonMises"] = {
    "Statistic": cvmRes.statistic,
    "PValue"   : cvmRes.pvalue,
    "IsNormal" : cvmRes.pvalue > alphaLevel,
    "IsValid"  : True,
  }

  # Perform Lilliefors test for normality.
  lfStatistic, lfPValue = lilliefors(data)
  validation["Lilliefors"] = {
    "Statistic": lfStatistic,
    "PValue"   : lfPValue,
    "IsNormal" : lfPValue > alphaLevel,
    "IsValid"  : True,
  }

  # Determine overall normality based on the tests.
  normalityTests = [
    validation.get("ShapiroWilk", {}),
    validation.get("DAgostinoK2", {}),
    validation.get("JarqueBera", {}),
    validation.get("AndersonDarling", {}),
    validation.get("KolmogorovSmirnov", {}),
    validation.get("CramerVonMises", {}),
    validation.get("Lilliefors", {}),
  ]
  # Initialize counters.
  normalCount = 0
  validCount = 0
  # Iterate through the tests.
  for test in normalityTests:
    # Check if the test is valid.
    if (test.get("IsValid", False)):
      # Increment the valid count.
      validCount += 1
      # Check if the test indicates normality.
      if (test.get("IsNormal", False)):
        # Increment the normal count.
        normalCount += 1

  # Determine if the data is normal based on the majority of valid tests.
  validation["IsNormal"] = normalCount > (validCount / 2)
  # Determine if the data is approximately normal.
  validation["IsApproximatelyNormal"] = normalCount >= (validCount / 2)

  # Provide a recommendation based on normality.
  if (validation["IsNormal"]):
    # Set recommendation to use parametric methods.
    validation["Recommendation"] = "Use parametric methods."
    # Set rationale for parametric methods.
    validation["Rationale"] = (
      "Data is normal and parametric assumptions are satisfied."
    )
  elif (validation["IsApproximatelyNormal"]):
    # Set recommendation to use parametric methods with caution.
    validation["Recommendation"] = "Use parametric methods with caution."
    # Set rationale for caution.
    validation["Rationale"] = (
      "Data is approximately normal but minor deviations exist."
    )
  else:
    # Set recommendation to use non-parametric methods.
    validation["Recommendation"] = "Use non-parametric methods."
    # Set rationale for non-parametric methods.
    validation["Rationale"] = (
      "Data is not normal and parametric assumptions are violated."
    )

  # Return the validation results.
  return validation


# Define the example data.
exampleData = [0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84]

# Validate normality before parametric testing.
results = ValidateNormalityAndRecommendMethods(exampleData)
# Print the validation results.
print("Normality Validation and Method Recommendation Results:")
# Print the sample size.
print("- Sample Size:", results["SampleSize"])
# Print the alpha level.
print("- Alpha Level:", results["AlphaLevel"])
# Print the skewness.
print("- Skewness:", round(results["Skewness"], 4))
# Print the kurtosis.
print("- Kurtosis:", round(results["Kurtosis"], 4))
# Print a separator.
print("-" * 50)
# Define the test names to iterate.
testNames = [
  "ShapiroWilk",
  "DAgostinoK2",
  "JarqueBera",
  "AndersonDarling",
  "KolmogorovSmirnov",
  "CramerVonMises",
  "Lilliefors"
]
# Iterate through the test names.
for testName in testNames:
  # Get the test results.
  testResults = results[testName]
  # Print the test name.
  print(f"- {testName} Results:")
  # Print the statistic.
  print("  - Statistic:", testResults["Statistic"])
  # Print the p-value.
  print("  - P-Value:", testResults["PValue"])
  # Print the normality flag.
  print("  - Is Normal:", testResults["IsNormal"])
  # Check for critical values.
  if ("CriticalValues" in testResults):
    # Print the critical values.
    print("  - Critical Values:", testResults["CriticalValues"])
  # Check for significance levels.
  if ("SignificanceLevels" in testResults):
    # Print the significance levels.
    print("  - Significance Levels:", testResults["SignificanceLevels"])
  # Check for validity flag.
  if ("IsValid" in testResults):
    # Print the validity flag.
    print("  - Is Valid:", testResults["IsValid"])
  # Check for parametric flag.
  if ("IsParametric" in testResults):
    # Print the parametric flag.
    print("  - Is Parametric:", testResults["IsParametric"])
  # Print a separator.
  print("-" * 50)
# Print the overall normality assessment.
print("- Overall Normality Assessment:", results["IsNormal"])
# Print the overall approximate normality assessment.
print(
  "- Overall Approximate Normality Assessment:",
  results["IsApproximatelyNormal"]
)
# Print the recommendation.
print("- Recommendation:", results["Recommendation"])
# Print the rationale.
print("- Rationale:", results["Rationale"])
