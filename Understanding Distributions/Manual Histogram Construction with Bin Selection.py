import matplotlib.pyplot as plt
import numpy as np


def ConstructHistogramManually(data, rule="manual", binCount=10):
  if (rule == "sturges"):
    # Calculate the number of bins using Sturges rule.
    binCount = int(np.floor(np.log2(len(data)) + 1))
    print(f"Using Sturges rule, bin count is: {binCount}")
  elif (rule == "sqrt"):
    # Calculate the number of bins using the square root rule.
    binCount = int(np.floor(np.sqrt(len(data))))
    print(f"Using square root rule, bin count is: {binCount}")
  else:
    binCount = int(binCount)  # Use the provided bin count.
    print(f"Using manual bin count: {binCount}")

  minValue = min(data)  # Calculate the minimum value.
  maxValue = max(data)  # Calculate the maximum value.
  rangeValue = maxValue - minValue  # Calculate the range.
  binWidth = rangeValue / binCount  # Calculate the bin width.

  # Initialize the histogram results dictionary.
  histogramResults = {
    "SampleSize": len(data),
    "BinCount"  : binCount,
    "MinValue"  : minValue,
    "MaxValue"  : maxValue,
    "Range"     : rangeValue,
    "BinWidth"  : binWidth,
  }

  binEdges = []  # Initialize the bin edges list.
  binCounts = []  # Initialize the bin counts list.
  # Calculate the bin edges.
  for i in range(binCount + 1):
    edge = minValue + i * binWidth  # Calculate the bin edge.
    binEdges.append(edge)  # Append the bin edge.
  # Store the bin edges.
  histogramResults["BinEdges"] = binEdges

  # Count observations in each bin.
  for i in range(binCount):
    count = 0  # Initialize the count.
    # Count observations in the current bin.
    for observation in data:
      # Check if observation falls in the current bin.
      if (observation >= binEdges[i] and observation < binEdges[i + 1]):
        count += 1  # Increment the count.
    # Handle the last bin edge case.
    if (i == binCount - 1):
      # Include observations equal to the maximum.
      for observation in data:
        # Check if observation equals the maximum.
        if (observation == maxValue):
          count += 1  # Increment the count.
    binCounts.append(count)  # Append the bin count.
  # Store the bin counts.
  histogramResults["BinCounts"] = binCounts
  # Calculate the relative frequencies.
  relativeFrequencies = [count / len(data) for count in binCounts]
  # Store the relative frequencies.
  histogramResults["RelativeFrequencies"] = relativeFrequencies
  return histogramResults  # Return the histogram results.


# Define the example data.
exampleData = [0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84]

for rule in ["sturges", "sqrt", "manual"]:
  # Construct the histogram manually.
  results = ConstructHistogramManually(
    exampleData,  # Data to construct the histogram from.
    rule=rule,  # Bin selection rule (manual, sturges, sqrt).
    binCount=5,  # Number of bins to use in the histogram.
  )
  # Print the manual histogram results.
  print("Manual Histogram Construction:")
  print("- Sample Size", results["SampleSize"])
  print("- Bin Count", results["BinCount"])
  print("- Minimum Value", round(results["MinValue"], 4))
  print("- Maximum Value", round(results["MaxValue"], 4))
  print("- Range", round(results["Range"], 4))
  print("- Bin Width", round(results["BinWidth"], 4))
  print(
    "- Bin Edges",
    [round(edge, 4) for edge in results["BinEdges"]]
  )
  print("- Bin Counts", results["BinCounts"])
  print(
    "- Relative Frequencies",
    [round(freq, 4) for freq in results["RelativeFrequencies"]]
  )

numpyHistogram = np.histogram(exampleData, bins=5)
print("\nNumpy Verification:")
print("- Bin Counts:", numpyHistogram[0])
print("- Bin Edges:", numpyHistogram[1])

# Plot the histogram using matplotlib.
plt.hist(exampleData, bins=5, edgecolor="black")
plt.title("Histogram of Example Data", fontsize=16)
plt.xlabel("Value", fontsize=14)
plt.ylabel("Frequency", fontsize=14)
plt.grid(axis="y", alpha=0.75)
plt.gca().set_axisbelow(True)  # Plot grid below the bars.
binEdges = results["BinEdges"]  # Plot values on top of the bars.
binCounts = results["BinCounts"]
for i in range(len(binCounts)):
  plt.text(
    binEdges[i] + (binEdges[i + 1] - binEdges[i]) / 2,  # X position.
    binCounts[i],  # Y position (height of the bar).
    str(binCounts[i]),  # Text to display (bin count).
    ha="center",  # Horizontal alignment.
    va="bottom",  # Vertical alignment.
    fontsize=12,  # Font size.
    color="black"  # Text color.
  )
plt.tight_layout()  # Adjust layout to prevent clipping of labels.
plt.savefig("[UD] Manual Histogram Construction.pdf")  # Save the figure.
plt.show()  # Display the figure.
plt.close()  # Close the figure to free memory.
