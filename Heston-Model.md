# Heston Model

The Heston Model is a stochastic volatility model used to price options. Unlike the Black-Scholes model, which assumes constant volatility, the Heston Model assumes that volatility is a random process itself. This allows the model to capture the volatility smile observed in the market.

## Heston Model Dynamics

The Heston Model describes the dynamics of the underlying asset price \( S_t \) and its variance \( v_t \) using the following system of stochastic differential equations (SDEs):


$$ 
\begin{cases}
dS_t = \mu S_t dt + \sqrt{v_t} S_t dW_t^S \\
dv_t = \kappa (\theta - v_t) dt + \sigma \sqrt{v_t} dW_t^v \\
dW_t^S dW_t^v = \rho dt
\end{cases}
$$

where:
- $S_t$ is the price of the underlying asset at time $t$.
- $v_t$ is the variance of the asset price at time $t$.
- $\mu$ is the drift rate of the asset price.
- $\kappa$ is the rate at which $v_t$ reverts to the long-term variance $\theta$.
- $\theta$ is the long-term variance.
- $\sigma$ is the volatility of the variance process (volatility of volatility).
- $\rho$ is the correlation between the two Wiener processes $W_t^S$ and $W_t^v$.
- $W_t^S$ and $W_t^v$ are two Wiener processes.

## Closed-Form Solution

The Heston Model has a closed-form solution for European call options, derived using characteristic functions and Fourier transform techniques. The price of a European call option can be expressed as:

$$ C(S_t, K, T) = S_t P_1 - K e^{-r(T-t)} P_2 $$

where:
- $K$ is the strike price.
- $T$ is the time to maturity.
- $r$ is the risk-free interest rate.
- $P_1$ and $P_2$ are probabilities calculated using characteristic functions.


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

