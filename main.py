import os
import json
import pypdf
from dotenv import load_dotenv
from openai import AzureOpenAI
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# --- Application Setup ---

# Load environment variables from a .env file
load_dotenv()

# Create the FastAPI app instance
app = FastAPI()

# --- CORS (Cross-Origin Resource Sharing) ---
# This is crucial for allowing your web/mobile app to call the API
origins = [
    "*",  # In production, you should restrict this to your app's domain
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load and Check Azure Credentials on Startup ---
# This reads the variables once when the server starts
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("OPENAI_API_KEY")
api_version = os.getenv("OPENAI_API_VERSION")
deployment_name = os.getenv("AZURE_DEPLOYMENT_NAME")

# --- Helper Function for PDF Processing ---
# This keeps the main endpoint clean
def get_text_from_pdf(file_stream) -> str:
    try:
        reader = pypdf.PdfReader(file_stream)
        pdf_text = ""
        for page in reader.pages:
            pdf_text += page.extract_text() + " "  # Added a space for better text flow
        
        if not pdf_text.strip():
            print("WARNING: Extracted text is empty. The PDF might be an image.")
            return ""

        print("PDF text extracted successfully.")
        return pdf_text
    except Exception as e:
        print(f"Error reading PDF: {e}")
        # Raise an exception that FastAPI can handle
        raise HTTPException(status_code=400, detail=f"Error processing PDF: {e}")

# --- API Endpoints ---

@app.get("/")
def read_root():
    """A simple endpoint to check if the API is running."""
    return {"status": "Expense Tracker API is running"}


@app.post("/analyze-pdf/")
async def analyze_pdf(pdf_file: UploadFile = File(...)):
    """
    This is the main endpoint. It accepts a PDF file, analyzes it,
    and returns the expense report as JSON.
    """
    # 1. Validate the uploaded file type
    if pdf_file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a PDF.")

    # 2. Check that all environment variables are loaded
    if not all([endpoint, api_key, api_version, deployment_name]):
        print("ERROR: Server is missing one or more Azure environment variables.")
        raise HTTPException(status_code=500, detail="Server configuration error.")

    # 3. Extract text from the PDF
    # We pass pdf_file.file, which is a file-like object
    transaction_text = get_text_from_pdf(pdf_file.file)
    if not transaction_text:
        raise HTTPException(status_code=400, detail="Could not extract text from PDF. It may be an image or empty.")

    # 4. Your original, final prompt
    prompt = f"""
    Analyze the provided transaction history. Your task is to categorize each transaction based on the guide below and calculate the total sum for each category.

    **Categorization Guide:**
    - `Friends & Family`: Transactions to/from a person's name (e.g., Ankit Kumar).
    - `Entertainment/Streaming`: OTT platforms (e.g., Netflix, Spotify , PrimeVideos , AltBalaji).
    - `Food/Groceries`: Food delivery and groceries (e.g., Zomato, Swiggy, MagicPin, Dominos).
    - `Shopping/Ecommerce`: Online shopping (e.g., Amazon, Flipkart, MaxFashion, M&M, Zara, Ajio, Myntra, Shein, Ekart).
    - `Recharge/Telecom`: Mobile/DTH recharges (e.g., Airtel, Jio).
    - `Travel/Cab`: Cabs and travel (e.g., Uber, Ola, Rapido).
    - `Utilities`: Bills (e.g., NPCL, BSES, CaratLane).
    - `Business`: Business services (e.g., AWS, Razorpay).
    - `Other/Unknown`: Anything that doesn't fit the other categories.

    **Calculation Rules:**
    - Expenses/debits are NEGATIVE numbers.
    - Income/credits are POSITIVE numbers.
    - `Summary.Total_Expense` is the net sum of all transactions.
    - `Summary.Avg_Daily_Expense` is `Total_Expense` / 30.
    - `Summary.Avg_Monthly_Expense` is `Total_Expense`.

    Your output must be a JSON object with keys for each category and a 'Summary' object.

    **Transaction History:**
    ---
    {transaction_text}
    ---
    """

    # 5. Call the Azure OpenAI API
    try:
        client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
        )
        print("Sending request to Azure deployment...")
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You are a helpful financial assistant that only outputs valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=4096,
            response_format={"type": "json_object"},
        )
        
        json_response = response.choices[0].message.content

        # 6. Parse and return the result
        parsed_json = json.loads(json_response)
        return parsed_json

    except json.JSONDecodeError as e:
        print(f"CRITICAL ERROR: The AI returned a broken JSON object. Error: {e}")
        raise HTTPException(status_code=500, detail="Failed to parse AI response.")
    except Exception as e:
        print(f"An error occurred with the Azure OpenAI API: {e}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")