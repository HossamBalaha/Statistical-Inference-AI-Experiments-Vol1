import numpy as np


def CalculateTukeyLadderTransformationManually(observations, power):
  calculationResults = {}  # Initialize the results' dictionary.
  # Store the power parameter.
  calculationResults["Power"] = power
  # Check for non-positive values when power <= 0.
  if (power <= 0):
    hasNonPositive = any(x <= 0 for x in observations)
    calculationResults["HasNonPositive"] = hasNonPositive
    calculationResults["IsValid"] = not hasNonPositive
  else:
    calculationResults["HasNonPositive"] = False
    calculationResults["IsValid"] = True
  # Apply Tukey ladder transformation.
  if (calculationResults["IsValid"]):
    if (power != 0):
      transformedValues = [x ** power for x in observations]
    else:
      transformedValues = [np.log(x) for x in observations]
    # Store transformed values.
    calculationResults["TransformedValues"] = transformedValues
    # Calculate transformed statistics.
    calculationResults["TransformedMean"] = np.mean(transformedValues)
    calculationResults["TransformedStd"] = np.std(
      transformedValues, ddof=1
    )
  else:
    calculationResults["TransformedValues"] = None
    calculationResults["TransformedMean"] = None
    calculationResults["TransformedStd"] = None
  return calculationResults  # Return the calculation results.


# Define example positively skewed observations.
skewedObservations = [0.82, 0.85, 0.81, 0.84, 0.83, 1.20, 1.45, 0.79]

# Apply transformations across Tukey's ladder.
powers = [2, 1, 0.5, 0, -0.5, -1]
ladderResults = {}
for p in powers:
  result = CalculateTukeyLadderTransformationManually(
    skewedObservations, power=p
  )
  ladderResults[p] = result

# Print transformation comparison grid.
print("Tukeys Ladder of Powers - Transformation Comparison:")
print(
  "{:<8} {:<12} {:<12} {:<12}"
  .format("Power", "Mean", "Std", "Valid")
)
print("-" * 44)
for p in powers:
  r = ladderResults[p]
  mean = "{:.4f}".format(r["TransformedMean"]) if r["IsValid"] else "N/A"
  std = "{:.4f}".format(r["TransformedStd"]) if r["IsValid"] else "N/A"
  validStr = "Yes" if r["IsValid"] else "No"
  print("{:<8} {:<12} {:<12} {:<12}".format(p, mean, std, validStr))

# Verify using numpy for power = 0.5.
p = 0.5
result = CalculateTukeyLadderTransformationManually(
  skewedObservations, power=p
)
numpyTransformed = [x ** p for x in skewedObservations]
print("\nNumpy Verification (p = 0.5):")
print("- Manual:", [round(x, 4) for x in result["TransformedValues"]])
print("- Numpy:", [round(x, 4) for x in numpyTransformed])
print("- Match:", all(
  abs(m - n) < 1e-10
  for m, n in zip(result["TransformedValues"], numpyTransformed)
))
