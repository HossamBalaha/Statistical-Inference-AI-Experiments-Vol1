# Import the numpy module for the variance-collapse check.
import numpy as np
# Import the scipy stats module for normality testing.
from scipy.stats import shapiro


# Define the function to validate parametric assumptions.
def ValidateParametricAssumptions(rawGroups):
  validationResults = {}  # Initialize the results' dictionary.
  shapiroPValues = []  # A list to store the Shapiro-Wilk p-values.
  # Initialize a list to store groups whose variance collapsed.
  degenerateGroups = []
  # Iterate through each raw group to test normality.
  for groupName, scores in rawGroups.items():
    # Flag the group when its transformed spread is numerically zero.
    if (np.ptp(scores) < 1e-12):
      # Record the degenerate group name for the audit trail.
      degenerateGroups.append(groupName)
    # Compute the Shapiro-Wilk test statistic and p-value.
    stat, pValue = shapiro(scores)
    # Store the p-value in the list.
    shapiroPValues.append(pValue)
    # Store the individual Shapiro-Wilk p-value.
    validationResults[f"{groupName}_Shapiro_p"] = pValue
  # Store the degenerate group names.
  validationResults["DegenerateGroups"] = degenerateGroups
  # Require non-significant normality tests and no degenerate group.
  normalityMet = all((p > 0.05) for p in shapiroPValues) and (
      len(degenerateGroups) == 0
  )
  # Store the overall readiness flag for Welch's ANOVA.
  validationResults["ReadyForWelchANOVA"] = normalityMet
  return validationResults  # Return the results' dictionary.


# Results are from Phase 4.
baseTransformed = {
  "TransformedScores": [
    0.17319591, 0.17319591, 0.17319591, 0.17319591, 0.17319591,
    0.17319591, 0.17319591, 0.17319591, 0.17319591, 0.17319591
  ]
}
instructTransformed = {
  "TransformedScores": [
    0.19990532, 0.19990532, 0.19990532, 0.19990532, 0.19990532,
    0.19990532, 0.19990532, 0.19990532, 0.19990532, 0.19990532
  ]
}
prexTransformed = {
  "TransformedScores": [
    9.39966136, 9.9378866, 9.67096972, 10.20064804, 9.39966136,
    9.9378866, 9.67096972, 10.4594692, 10.4594692, 10.4594692
  ]
}

# Group the transformed scores for validation.
transformedGroups = {
  "Base"    : baseTransformed["TransformedScores"],
  "Instruct": instructTransformed["TransformedScores"],
  "LLM"     : prexTransformed["TransformedScores"]
}
# Validate the parametric assumptions.
validationResultsPhase5 = ValidateParametricAssumptions(transformedGroups)

# Print the validation results.
print("Case 3 - Phase 5: Post-Transformation Validation")
print(
  "- Base Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase5["Base_Shapiro_p"])
)
print(
  "- Instruct Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase5["Instruct_Shapiro_p"])
)
print(
  "- LLM Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase5["LLM_Shapiro_p"])
)
print(
  "- Degenerate Groups: {}"
  .format(", ".join(validationResultsPhase5["DegenerateGroups"]))
)
print(
  "- Ready for Welchs ANOVA: {}"
  .format(validationResultsPhase5["ReadyForWelchANOVA"])
)
