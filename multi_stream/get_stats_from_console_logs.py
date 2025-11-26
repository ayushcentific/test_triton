import re

log = """
ream_7] End of stream reached
[stream_7] Stream stopped. Total frames: 9000, Avg FPS: 24.0Avg CPU: 21.00444444444444, Avg GPU: 80.53333333333333
[stream_8] End of stream reached
[stream_8] Stream stopped. Total frames: 9000, Avg FPS: 23.8Avg CPU: 21.045555555555552, Avg GPU: 79.65555555555555
[stream_20] End of stream reached
[stream_20] Stream stopped. Total frames: 9000, Avg FPS: 23.1Avg CPU: 20.85444444444444, Avg GPU: 80.7
[stream_0] End of stream reached
[stream_0] Stream stopped. Total frames: 9000, Avg FPS: 22.5Avg CPU: 21.075555555555546, Avg GPU: 78.42222222222222
[stream_26] End of stream reached
[stream_26] Stream stopped. Total frames: 9000, Avg FPS: 22.3Avg CPU: 21.139999999999997, Avg GPU: 82.1
[stream_13] End of stream reached
[stream_13] Stream stopped. Total frames: 9000, Avg FPS: 21.9Avg CPU: 20.91333333333333, Avg GPU: 82.11111111111111
[stream_17] End of stream reached
[stream_17] Stream stopped. Total frames: 9000, Avg FPS: 21.7Avg CPU: 21.12333333333333, Avg GPU: 81.36666666666666
[stream_10] End of stream reached
[stream_10] Stream stopped. Total frames: 9000, Avg FPS: 21.7Avg CPU: 21.196666666666662, Avg GPU: 82.15555555555555
[stream_3] End of stream reached
[stream_3] Stream stopped. Total frames: 9000, Avg FPS: 21.4Avg CPU: 21.025555555555556, Avg GPU: 82.52222222222223
[stream_9] End of stream reached
[stream_9] Stream stopped. Total frames: 9000, Avg FPS: 21.4Avg CPU: 20.970000000000002, Avg GPU: 80.7
[stream_23] End of stream reached
[stream_23] Stream stopped. Total frames: 9000, Avg FPS: 21.3Avg CPU: 20.996666666666673, Avg GPU: 79.8
[stream_6] End of stream reached
[stream_6] Stream stopped. Total frames: 9000, Avg FPS: 21.3Avg CPU: 20.854444444444447, Avg GPU: 81.63333333333334
[stream_18] End of stream reached
[stream_18] Stream stopped. Total frames: 9000, Avg FPS: 20.9Avg CPU: 20.946666666666665, Avg GPU: 81.34444444444445
[stream_29] End of stream reached
[stream_29] Stream stopped. Total frames: 9000, Avg FPS: 20.8Avg CPU: 21.027777777777775, Avg GPU: 81.65555555555555
[stream_25] End of stream reached
[stream_25] Stream stopped. Total frames: 9000, Avg FPS: 20.8Avg CPU: 20.872222222222224, Avg GPU: 80.9888888888889
[stream_30] End of stream reached
[stream_30] Stream stopped. Total frames: 9000, Avg FPS: 20.5Avg CPU: 20.71666666666666, Avg GPU: 81.4
[stream_15] End of stream reached
[stream_15] Stream stopped. Total frames: 9000, Avg FPS: 20.3Avg CPU: 20.897777777777772, Avg GPU: 82.76666666666667
[stream_16] End of stream reached
[stream_16] Stream stopped. Total frames: 9000, Avg FPS: 20.2Avg CPU: 20.835555555555565, Avg GPU: 82.41111111111111
[stream_24] End of stream reached
[stream_24] Stream stopped. Total frames: 9000, Avg FPS: 20.2Avg CPU: 20.80444444444444, Avg GPU: 80.81111111111112
[stream_21] End of stream reached
[stream_21] Stream stopped. Total frames: 9000, Avg FPS: 20.2Avg CPU: 20.786666666666672, Avg GPU: 80.46666666666667
[stream_14] End of stream reached
[stream_14] Stream stopped. Total frames: 9000, Avg FPS: 20.2Avg CPU: 20.838888888888885, Avg GPU: 80.4
[stream_19] End of stream reached
[stream_19] Stream stopped. Total frames: 9000, Avg FPS: 19.7Avg CPU: 20.623333333333328, Avg GPU: 80.78888888888889
[stream_27] End of stream reached
[stream_27] Stream stopped. Total frames: 9000, Avg FPS: 19.4Avg CPU: 20.68666666666667, Avg GPU: 79.7
[stream_1] End of stream reached
[stream_1] Stream stopped. Total frames: 9000, Avg FPS: 19.4Avg CPU: 20.66444444444445, Avg GPU: 79.2
[stream_31] End of stream reached
[stream_31] Stream stopped. Total frames: 9000, Avg FPS: 19.4Avg CPU: 20.691111111111113, Avg GPU: 79.8
[stream_22] End of stream reached
[stream_22] Stream stopped. Total frames: 9000, Avg FPS: 19.4Avg CPU: 20.564444444444444, Avg GPU: 79.67777777777778
[stream_11] End of stream reached
[stream_11] Stream stopped. Total frames: 9000, Avg FPS: 19.3Avg CPU: 20.53111111111112, Avg GPU: 79.36666666666666
[stream_12] End of stream reached
[stream_12] Stream stopped. Total frames: 9000, Avg FPS: 19.2Avg CPU: 20.61333333333334, Avg GPU: 80.63333333333334
[stream_5] End of stream reached
[stream_5] Stream stopped. Total frames: 9000, Avg FPS: 19.0Avg CPU: 20.163333333333338, Avg GPU: 78.23333333333333
[stream_2] End of stream reached
[stream_2] Stream stopped. Total frames: 9000, Avg FPS: 18.8Avg CPU: 20.175555555555555, Avg GPU: 77.23333333333333
[stream_4] End of stream reached
[stream_4] Stream stopped. Total frames: 9000, Avg FPS: 18.7Avg CPU: 20.166666666666668, Avg GPU: 76.3
[stream_28] End of stream reached
[stream_28] Stream stopped. Total frames: 9000, Avg FPS: 18.7Avg CPU: 20.12, Avg GPU: 74.27777777777777

"""

# Regex to extract Avg FPS, Avg CPU, Avg GPU values
pattern = r"Avg FPS:\s*([\d\.]+)Avg CPU:\s*([\d\.]+), Avg GPU:\s*([\d\.]+)"

matches = re.findall(pattern, log)

fps_values = [float(m[0]) for m in matches]
cpu_values = [float(m[1]) for m in matches]
gpu_values = [float(m[2]) for m in matches]

# Summaries
fps_sum = sum(fps_values)
cpu_sum = sum(cpu_values)
gpu_sum = sum(gpu_values)

fps_avg = fps_sum / len(fps_values)
cpu_avg = cpu_sum / len(cpu_values)
gpu_avg = gpu_sum / len(gpu_values)

print("FPS values:", fps_values)
print("CPU values:", cpu_values)
print("GPU values:", gpu_values)

print("\nSum FPS:", fps_sum)
print("Sum CPU:", cpu_sum)
print("Sum GPU:", gpu_sum)

print("\nAvg FPS:", fps_avg)
print("Avg CPU:", cpu_avg)
print("Avg GPU:", gpu_avg)
