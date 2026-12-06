from DescriptiveStatisticsHelper import DescriptiveStatisticsHelper


def ApplyIQRFilter(observations, multiplier=1.5):
  statsHelper = DescriptiveStatisticsHelper()

  # Compute the IQR and fences.
  q1 = statsHelper.Percentile(observations, 25)
  q3 = statsHelper.Percentile(observations, 75)
  iqr = q3 - q1
  lowerFence = q1 - multiplier * iqr
  upperFence = q3 + multiplier * iqr

  # Identify and separate outliers.
  outliers = [
    x for x in observations
    if ((x < lowerFence) or (x > upperFence))
  ]
  filtered = [
    x for x in observations
    if ((x >= lowerFence) and (x <= upperFence))
  ]

  return {
    "Q1"               : q1,
    "Q3"               : q3,
    "IQR"              : iqr,
    "OriginalCount"    : len(observations),
    "FilteredCount"    : len(filtered),
    "OutlierCount"     : len(outliers),
    "OutlierProportion": len(outliers) / len(observations),
    "LowerFence"       : lowerFence,
    "UpperFence"       : upperFence,
    "Outliers"         : outliers,
    "FilteredData"     : filtered
  }


# Example usage with classification accuracy data.
exampleData = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.50
]
filterResults = ApplyIQRFilter(exampleData)

print("IQR Filtering Results:")
print("- Original observations:", filterResults["OriginalCount"])
print("- Q1 (25th percentile): {:.4f}".format(filterResults["Q1"]))
print("- Q3 (75th percentile): {:.4f}".format(filterResults["Q3"]))
print("- IQR:", "{:.4f}".format(filterResults["IQR"]))
print("- After filtering:", filterResults["FilteredCount"])
print(
  "- Outliers removed:", filterResults["OutlierCount"],
  "({:.1f}%)".format(filterResults["OutlierProportion"] * 100)
)
print(
  "- Fence bounds:",
  "Lower = {:.4f}".format(filterResults["LowerFence"]),
  "Upper = {:.4f}".format(filterResults["UpperFence"])
)
if (filterResults["Outliers"]):
  print("- Removed values:", filterResults["Outliers"])
