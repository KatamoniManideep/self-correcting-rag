from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    mongo_uri: str = Field(alias="MONGO_URI", description="MongoDB connection string")
    gemini_api_key: str = Field(alias="GEMINI_API_KEY", description="Google Gemini API key")
    
    # Configure Pydantic to read from the .env file in local development
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8", 
        extra="ignore"
    )

# Instantiate the settings object to validate configuration on startup
try:
    settings = Settings()
except Exception as e:
    import sys
    print(f"CRITICAL: Failed to load environment variables. {e}")
    sys.exit(1)
