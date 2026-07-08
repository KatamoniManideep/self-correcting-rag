from motor.motor_asyncio import AsyncIOMotorClient
from src.core.config import settings

class MongoDBManager:
    client: AsyncIOMotorClient = None
    db = None
    
    @classmethod
    def connect(cls):
        if cls.client is None:
            # We add uuidRepresentation="standard" as recommended by modern motor/pymongo
            cls.client = AsyncIOMotorClient(settings.mongo_uri, uuidRepresentation="standard")
            cls.db = cls.client.get_default_database()
            if cls.db.name is None:
                cls.db = cls.client["crag_db"]
            print("Connected to MongoDB Atlas.")
            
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
