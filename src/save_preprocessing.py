import numpy as np
from pathlib import Path

data = np.load("uci_har_processed_data.npz")

channel_mean = data["channel_mean"]
channel_std = data["channel_std"]

Path("preprocessing").mkdir(exist_ok=True)

np.save("preprocessing/channel_mean.npy", channel_mean)
np.save("preprocessing/channel_std.npy", channel_std)

print("Preprocessing parameters saved successfully!")
print("Mean shape:", channel_mean.shape)
print("Std shape:", channel_std.shape)