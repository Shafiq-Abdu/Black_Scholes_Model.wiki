'''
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
  print(f"Historical volatility of {symbol}: {sigma}")  #To play