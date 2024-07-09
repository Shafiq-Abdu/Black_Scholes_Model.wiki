```python
import numpy as np
from scipy.integrate import quad

# Heston model parameters
kappa = 2.0
theta = 0.01
sigma = 0.2
rho = -0.7
v0 = 0.01
r = 0.05

def char_func(u, T, S0, K):
    alpha = -u * u / 2 - 1j * u / 2
    beta = kappa - rho * sigma * 1j * u
    gamma = sigma ** 2 / 2
    D = np.sqrt(beta ** 2 - 4 * alpha * gamma)
    G = (beta - D) / (beta + D)
    C = r * 1j * u * T + (kappa * theta / sigma ** 2) * ((beta - D) * T - 2 * np.log((1 - G * np.exp(-D * T)) / (1 - G)))
    D = ((beta - D) * (1 - np.exp(-D * T))) / (1 - G * np.exp(-D * T))
    return np.exp(C + D * v0 + 1j * u * np.log(S0))

def P_j(j, S0, K, T):
    def integrand(u):
        return np.real((np.exp(-1j * u * np.log(K)) * char_func(u - (j - 1) * 1j, T, S0, K)) / (1j * u))
    return 0.5 + (1 / np.pi) * quad(integrand, 0, np.inf)[0]

def heston_call_price(S0, K, T):
    return S0 * P_j(1, S0, K, T) - K * np.exp(-r * T) * P_j(2, S0, K, T)

# Example usage
S0 = 100  # Initial stock price
K = 100   # Strike price
T = 1     # Time to maturity in years

call_price = heston_call_price(S0, K, T)
print(f"Heston call option price: {call_price:.2f}")

