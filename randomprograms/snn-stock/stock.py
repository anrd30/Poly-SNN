import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt

# 1. Pull Real-World Economic Data (USD to INR)
# Using 1-minute intervals for 'High Frequency' feel
print("Fetching real-time economic spikes...")
ticker = "USDINR=X"
data = yf.download(ticker, period="1d", interval="1m")
prices = data['Close'].values

# 2. Convert Price Movements into 'Input Spikes'
# We calculate the rate of change. Sudden moves = High Voltage.
economic_shocks = np.abs(np.diff(prices)) * 100  # Scale for visibility

# 3. The LIF Neuron (The 'Brain' of the Trader)
v_threshold = 0.5   # The 'Policy Change' threshold
tau = 5.0           # Economy's memory (leak)
v = 0.0             # Initial state of the 'Market Mind'
spikes = []

# Process the Windows of time
for i, shock in enumerate(economic_shocks):
    # Leaky Integrate-and-Fire Logic
    v = v + (-v/tau + shock)
    
    if v >= v_threshold:
        spikes.append(i)
        v = 0.1 # Reset (Refractory period)

# 4. Results
print(f"Analysis complete for {ticker}")
print(f"Number of 'Volatility Spikes' detected: {len(spikes)}")
if len(spikes) > 0:
    print(f"First major shock detected at minute: {spikes[0]}")


# 5. Visualization
plt.figure(figsize=(12, 6))
plt.plot(prices, label='USD/INR Price', color='blue')

# Mark the spikes
spike_times = data.index[spikes]
plt.scatter(spike_times, prices[spikes], color='red', s=100, zorder=5, label='Market Spikes')

plt.title('Spiking Neural Network: USD/INR Volatility')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.show()