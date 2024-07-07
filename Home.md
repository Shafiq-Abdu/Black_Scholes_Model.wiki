# Black-Scholes Model for Option Pricing

The Black-Scholes model is a mathematical model for pricing European options and derivatives. It was first introduced by Fischer Black and Myron Scholes in 1973. The model assumes that the price of the underlying asset follows a geometric Brownian motion with constant drift and volatility.

## Black-Scholes Formula

### Call Option
The price of a European call option is given by the formula:

$$
C = S_0 N(d_1) - X e^{-rT} N(d_2)
$$


### Put Option
The price of a European put option is given by the formula:

$$
P = X e^{-rT} N(-d_2) - S_0 N(-d_1) \]
$$

### Where:
- $S_0$: Current stock price
- $X$: Strike price
- $r$: Risk-free interest rate
- $T$: Time to maturity (in years)
- $\sigma$: Volatility of the stock
- $N(\cdot)$: Cumulative distribution function of the standard normal distribution

### Intermediate Calculations:
- $d_1$ and $d_2$ are calculated as follows:

 $$
 d_1 = \frac{\ln(S_0 / X) + (r + \sigma^2 / 2)T}{\sigma \sqrt{T}}
 $$

 $$
 d_2 = d_1 - \sigma \sqrt{T}
 $$


### Assumptions of the Black-Scholes Model:
1. The stock price follows a geometric Brownian motion with constant drift and volatility.
2. There are no arbitrage opportunities.
3. Markets are frictionless (no transaction costs or taxes).
4. The risk-free interest rate is constant and known.
5. The option can only be exercised at expiration (European option).

### Python Implementation

Here's a Python implementation of the Black-Scholes model:

```python
import numpy as np
from scipy.stats import norm

def d1(S, X, T, r, sigma):
    return (np.log(S / X) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

def d2(S, X, T, r, sigma):
    return d1(S, X, T, r, sigma) - sigma * np.sqrt(T)

def call_option_price(S, X, T, r, sigma):
    D1 = d1(S, X, T, r, sigma)
    D2 = d2(S, X, T, r, sigma)
    return S * norm.cdf(D1) - X * np.exp(-r * T) * norm.cdf(D2)

def put_option_price(S, X, T, r, sigma):
    D1 = d1(S, X, T, r, sigma)
    D2 = d2(S, X, T, r, sigma)
    return X * np.exp(-r * T) * norm.cdf(-D2) - S * norm.cdf(-D1)

# Example usage
S = 100  # Current stock price
X = 100  # Strike price
T = 1    # Time to maturity (1 year)
r = 0.05 # Risk-free interest rate (5%)
sigma = 0.2 # Volatility (20%)

call_price = call_option_price(S, X, T, r, sigma)
put_price = put_option_price(S, X, T, r, sigma)

print(f"Call Option Price: {call_price}")
print(f"Put Option Price: {put_price}")
```

### Dirty your hands with live market data

```python
import yfinance as yf #install and import
def fetch_stock_price(symbol):
    stock = yf.Ticker(symbol)
    current_price = stock.history(period='1d')['Close'].iloc[0]
    return current_price

def fetch_historical_volatility(symbol, period='1y'):
    stock = yf.Ticker(symbol)
    hist = stock.history(period=period)
    hist['Returns'] = hist['Close'].pct_change()
    volatility = hist['Returns'].std() * np.sqrt(252)  # Annualize the volatility
    return volatility

def data(symbol):
  S = fetch_stock_price(symbol)
  sigma = fetch_historical_volatility(symbol)
  print(f"Current stock price of {symbol}: {S}")
  print(f"Historical volatility of {symbol}: {sigma}")
```
Output data for few famous stocks ( Apple, Nifty50 India) _dated Jul 7,2024
```
data('AAPL')
Current stock price of AAPL: 226.33999633789062
Historical volatility of AAPL: 0.22163700750132392

data('NSEI')
Current stock price of ^NSEI: 24323.849609375
Historical volatility of ^NSEI: 0.1284186644775565
```
#Option pricing
Define Symbol, Strike_price , Time period (in days/365) , Rate of interest(r), say 0.05%.

```python
def option_price(symbol,X,T,r):
  S = fetch_stock_price(symbol)
  sigma = fetch_historical_volatility(symbol)
  # X = S  # Example strike price
  # T = 30/365  # Time to maturity (30 days)
  # r = 0.05  # Risk-free interest rate (5%)
  call_price = call_option_price(S, X, T, r, sigma)# Calculate option prices
  put_price = put_option_price(S, X, T, r, sigma)
  print(f"Call Option Price: {call_price}")
  print(f"Put Option Price: {put_price}")
```
Example: Symbol-Apple , Strike price = Spot price + 20 , Time to maturity - 30 days and Risk free interest -5%
##Note:
By Put Call parity for European options, Put and Call are defined on same strike price.

```python
data('AAPL')
```
```
Current stock price of AAPL: 226.33999633789062
Historical volatility of AAPL: 0.22163703664558812
```
Fix strike price(X) depending on Current Price .
```python
option_price('AAPL',227.00,30/365,0.05)
```
```
Call Option Price: 5.869668180158641
Put Option Price: 5.598709376742391
```
```python
data('^NSEI')
```
```
Current stock price of ^NSEI: 24323.849609375
Historical volatility of ^NSEI: 0.1284186644775565
```
Fix strike price(X) depending on Current Price .
```python
option_price('^NSEI',24320,7/365,0.05)
```
```
Call Option Price: 186.39417165326267
Put Option Price: 159.23519184468205
```
[Google Collab link](https://colab.research.google.com/drive/191v0UoxHzf8KOirlcMlprgq9gZW9LDcK?usp=sharing)
