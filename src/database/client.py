from motor.motor_asyncio import AsyncIOMotorClient
from src.core.config import settings

class MongoDBManager:
    client: AsyncIOMotorClient = None
    db = None
    
    @classmethod
    def connect(cls):
        if cls.client is None:
            cls.client = AsyncIOMotorClient(settings.mongo_uri, uuidRepresentation="standard")
            from pymongo.errors import ConfigurationError
            try:
                cls.db = cls.client.get_default_database()
            except ConfigurationError:
                cls.db = cls.client["agentic_rag_db"]
            print(f"Connected to MongoDB Atlas. Using database: {cls.db.name}")
            
    @classmethod
    def close(cls):
        if cls.client:
            cls.client.close()
            print("Closed MongoDB connection.")

    @classmethod
    def get_db(cls):
        if cls.db is None:
            cls.connect()
        return cls.db

db_manager = MongoDBManager()
