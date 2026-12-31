from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from langchain_openai import ChatOpenAI
import os

load_dotenv()
def get_llm():
    llm = ChatOpenAI(
    model="deepseek-v4.1-flash:free",
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ["LLM_BASE_URL"],
    temperature=0.7
    )
    return llm


DB_URL = os.getenv("DB_URL")

engine = create_engine(
    DB_URL,
    pool_pre_ping=True,
    echo=False
)

def get_db_connection():
    return engine.connect()

def test_connection():
    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1"))
            print("Database connected successfully!")
            print("Test query result:", result.scalar())

    except Exception as e:
        print("Database connection failed:", e)


if __name__ == "__main__":
    test_connection()