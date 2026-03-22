from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from tools import get_stock_price
from openai import OpenAI
import os
import json
import logging
import uvicorn
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in environment variables")

client = OpenAI(api_key=api_key)

app = FastAPI(title="Stock Price API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Tool (function) definition
tool_schema = {
    "type": "function",
    "function": {
        "name": "get_stock_price",
        "description": "Gets the current stock price of a company by symbol",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Ticker symbol like AAPL or TSLA"
                }
            },
            "required": ["symbol"]
        }
    }
}

@app.get("/")
async def root():
    return {"status": "ok", "message": "Stock Price API is running"}

@app.post("/chat")
async def chat(request: Request):
    try:
        # Get request body
        body = await request.json()
        messages = body.get("messages", [])
        
        if not messages:
            raise HTTPException(status_code=400, detail="No messages provided")

        logger.info(f"Received messages: {messages}")

        # Step 1: Get tool call suggestion from LLM
        first_response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages,
            tools=[tool_schema],
            tool_choice="auto"
        )

        msg = first_response.choices[0].message
        logger.info(f"First response: {msg}")

        if msg.tool_calls:
            tool_call = msg.tool_calls[0]
            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)

            logger.info(f"Tool call: {tool_name} with args: {tool_args}")

            # Step 2: Call the actual tool
            if tool_name == "get_stock_price":
                result = get_stock_price(**tool_args)
                logger.info(f"Tool result: {result}")

            # Step 3: Send tool output back to LLM
            followup_response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    *messages,
                    msg,
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result)
                    }
                ]
            )

            logger.info(f"Followup response: {followup_response.choices[0].message}")
            return JSONResponse(content=followup_response.choices[0].message.model_dump())

        return JSONResponse(content=msg.model_dump())

    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

def start():
    """Start the server with proper configuration"""
    try:
        logger.info("Starting Stock Price API server...")
        config = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=12345,
            log_level="info",
            reload=True
        )
        server = uvicorn.Server(config)
        server.run()
    except Exception as e:
        logger.error(f"Failed to start server: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    start()
