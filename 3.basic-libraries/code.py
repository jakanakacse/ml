import math
import statistics
import numpy as np
from scipy import stats

print("Math sqrt:", math.sqrt(16))
print("Math factorial:", math.factorial(5))

nums = [10, 20, 20, 30, 40]
print("Stats mean:", statistics.mean(nums))
print("Stats median:", statistics.median(nums))

arr = np.array(nums)
print("NumPy sum:", np.sum(arr))
print("NumPy shape:", arr.shape)

print("SciPy z-score:", stats.zscore(nums))
