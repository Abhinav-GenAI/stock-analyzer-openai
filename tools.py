import yfinance as yf
import logging

logger = logging.getLogger(__name__)

def get_stock_price(symbol: str):
    try:
        if not symbol:
            raise ValueError("Stock symbol cannot be empty")
            
        symbol = symbol.upper()
        logger.info(f"Fetching stock price for symbol: {symbol}")
        
        stock = yf.Ticker(symbol)
        info = stock.info
        
        if not info:
            logger.error(f"No data found for symbol: {symbol}")
            return {"error": f"Stock symbol '{symbol}' not found or no data available."}
            
        price = info.get("regularMarketPrice")
        name = info.get("shortName", symbol)
        
        if price is None:
            logger.error(f"No price data found for symbol: {symbol}")
            return {"error": f"Price data not available for '{symbol}'."}
            
        result = {
            "symbol": symbol,
            "name": name,
            "price": f"${price:.2f}"
        }
        
        logger.info(f"Successfully retrieved stock data: {result}")
        return result
        
    except Exception as e:
        logger.error(f"Error fetching stock price for {symbol}: {str(e)}", exc_info=True)
        return {"error": f"Error fetching stock price: {str(e)}"}
