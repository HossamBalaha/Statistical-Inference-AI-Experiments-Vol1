# Import the scipy stats module for normality testing.
from scipy.stats import shapiro


# Define the function to validate parametric assumptions.
def ValidateParametricAssumptions(rawGroups):
  validationResults = {} # Initialize the results' dictionary.
  # Initialize a list to store the Shapiro-Wilk p-values.
  shapiroPValues = []
  # Iterate through each raw group to test normality.
  for groupName, scores in rawGroups.items():
    # Compute the Shapiro-Wilk test statistic and p-value.
    stat, pValue = shapiro(scores)
    shapiroPValues.append(pValue) # Store the p-value in the list.
    # Store the individual Shapiro-Wilk p-value.
    validationResults[f"{groupName}_Shapiro_p"] = pValue
  # Determine if all normality assumptions are met.
  normalityMet = all((p > 0.05) for p in shapiroPValues)
  # Store the overall readiness flag for Welch's ANOVA.
  validationResults["ReadyForWelchANOVA"] = normalityMet
  return validationResults # Return the results' dictionary.


# Define explicit raw scores from Table 6.1.
baseScores = [0.41, 0.42, 0.40, 0.43, 0.41, 0.44, 0.42, 0.45, 0.48, 0.50]
resnetScores = [0.72, 0.74, 0.71, 0.73, 0.75, 0.72, 0.74, 0.05, 0.02, 0.08]
vitScores = [0.79, 0.81, 0.80, 0.82, 0.80, 0.81, 0.79, 0.82, 0.80, 0.81]

# Group the raw scores for validation.
rawGroups = {
  "Baseline": baseScores,
  "ResNet"  : resnetScores,
  "ViT"     : vitScores
}
# Validate the parametric assumptions.
validationResultsPhase2 = ValidateParametricAssumptions(rawGroups)
# Print the validation results.
print("Case 1 - Phase 2: Raw Data Parametric Assumption Validation")
print(
  "- Baseline Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase2["Baseline_Shapiro_p"])
)
print(
  "- ResNet Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase2["ResNet_Shapiro_p"])
)
print(
  "- ViT Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase2["ViT_Shapiro_p"])
)
print(
  "- Ready for Welchs ANOVA: {}"
  .format(validationResultsPhase2["ReadyForWelchANOVA"])
)
