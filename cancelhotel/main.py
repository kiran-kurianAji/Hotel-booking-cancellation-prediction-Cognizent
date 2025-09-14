# main.py - Updated Backend with Proper ML Integration
from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field, field_validator
from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import date, datetime, timedelta
import bcrypt
import jwt
import logging
import mysql.connector
import os
from decimal import Decimal
import uvicorn

# --- ML Model Import ---
from modelv6_refactored import (
    predict_cancellation_probability,
    train_model_from_database,
    get_predictor_instance,
    MLCancellationPredictor
)

# ----------------------------
# Config & Logging
# ----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Use environment variables for sensitive data
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "aghiya")  # Should be from env in production
DB_NAME = os.getenv("DB_NAME", "hotels")

# Database configuration for ML model
DB_CONFIG = {
    'host': DB_HOST,
    'user': DB_USER,
    'password': DB_PASSWORD,
    'database': DB_NAME
}

JWT_SECRET = os.getenv("JWT_SECRET", "fallback-secret-key")  # Should be secure in production
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 24

# Default occupancy when DB doesn't include max_occupancy column
ROOM_DEFAULT_MAX_OCCUPANCY = 4

# ML Model path
ML_MODEL_PATH = os.getenv("ML_MODEL_PATH", "cancellation_model.pkl")

# ----------------------------
# Initialize ML Predictor
# ----------------------------
# Initialize the ML predictor with database configuration
try:
    ml_predictor = get_predictor_instance(ML_MODEL_PATH, DB_CONFIG)
    logger.info("ML Predictor initialized successfully")
except Exception as e:
    logger.warning(f"Failed to initialize ML Predictor: {e}")
    ml_predictor = None

# ----------------------------
# MySQL Helper Functions
# ----------------------------
def get_connection():
    try:
        conn = mysql.connector.connect(
            host=DB_HOST,
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME,
            autocommit=False  # Explicit transaction control
        )
        return conn
    except mysql.connector.Error as e:
        logger.error(f"MySQL connection error: {e}")
        return None

def close_conn_cursor(conn, cursor):
    try:
        if cursor:
            cursor.close()
    finally:
        if conn:
            conn.close()

# ----------------------------
# Utility Functions
# ----------------------------
def hash_password(password: str) -> str:
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")

def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False

def create_jwt_token(user_data: dict) -> str:
    expiry = datetime.utcnow() + timedelta(hours=JWT_EXPIRATION_HOURS)
    payload = {**user_data, "exp": expiry, "iat": datetime.utcnow()}
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
    if isinstance(token, bytes):
        token = token.decode("utf-8")
    return token

def verify_jwt_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

security = HTTPBearer()

# ----------------------------
# Auth helpers
# ----------------------------
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    token_user = verify_jwt_token(token)
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM Users WHERE user_id=%s", (token_user["user_id"],))
        user = cursor.fetchone()
        if not user:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
        return user
    finally:
        close_conn_cursor(conn, cursor)

def require_role(allowed_roles: List[str]):
    def role_checker(current_user: dict = Depends(get_current_user)):
        if current_user.get("role") not in allowed_roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
        return current_user
    return role_checker

# ----------------------------
# Enums
# ----------------------------
class UserRole(str, Enum):
    USER = "USER"
    ADMIN = "ADMIN"

class BookingStatus(str, Enum):
    ACTIVE = "Active"
    CANCELLED = "Cancelled"
    COMPLETED = "Completed"

class MealPlan(str, Enum):
    BB = "Bed & Breakfast"
    HB = "Half Board"
    FB = "Full Board"
    SC = "Self Catering"

class MarketSegment(str, Enum):
    ONLINE = "Online"
    OFFLINE = "Offline"
    CORPORATE = "Corporate"
    GROUPS = "Groups"
    DIRECT = "Direct"

class OverbookingStatus(str, Enum):
    PENDING = "Pending"
    RESOLVED = "Resolved"

# ----------------------------
# Pydantic Models
# ----------------------------
class UserCreate(BaseModel):
    role: UserRole = UserRole.USER
    email: EmailStr
    password: str = Field(..., min_length=8)
    full_name: Optional[str] = Field(None, max_length=100)
    phone: Optional[str] = Field(None, pattern=r'^\+?[1-9]\d{1,14}')
    city: Optional[str] = Field(None, max_length=50)

    @field_validator("password")
    @classmethod
    def password_complexity(cls, v):
        if not any(char.isdigit() for char in v):
            raise ValueError("Password must contain a digit")
        if not any(char.isupper() for char in v):
            raise ValueError("Password must contain an uppercase letter")
        return v

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class RoomType(BaseModel):
    room_type: str = Field(..., max_length=50)
    total_rooms: int = Field(..., gt=0)
    available_rooms: int = Field(..., ge=0)
    price: float = Field(..., gt=0)

class RoomUpdate(BaseModel):
    total_rooms: Optional[int] = Field(None, gt=0)
    available_rooms: Optional[int] = Field(None, ge=0)
    price: Optional[float] = Field(None, gt=0)

class BookingCreate(BaseModel):
    room_id: int
    market_segment_type: Optional[MarketSegment] = MarketSegment.ONLINE
    no_of_children: int = Field(0, ge=0)
    no_of_adults: int = Field(1, ge=1)
    arrival_date: date
    departure_date: date
    type_of_meal_plan: Optional[MealPlan] = MealPlan.BB
    no_of_special_requests: int = Field(0, ge=0)

class BookingUpdate(BaseModel):
    status: Optional[BookingStatus] = None
    no_of_special_requests: Optional[int] = Field(None, ge=0)
    type_of_meal_plan: Optional[MealPlan] = None

class PredictionResult(BaseModel):
    booking_id: int
    cancellation_probability: float
    risk_level: str
    factors: Dict[str, Any]

# ----------------------------
# FastAPI App
# ----------------------------
app = FastAPI(title="Hotel Booking API with ML Predictions", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly for production
    allow_methods=["*"],
    allow_headers=["*"]
)

# ----------------------------
# Auth Endpoints
# ----------------------------
@app.post("/auth/register")
def register(user: UserCreate):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")

    cursor = conn.cursor(dictionary=True)
    try:
        # Check if email already exists
        cursor.execute("SELECT user_id FROM Users WHERE email=%s", (user.email,))
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="User with this email already exists")

        password_hash = hash_password(user.password)
        role_str = user.role.value if isinstance(user.role, Enum) else str(user.role)

        insert_q = """
            INSERT INTO Users (role, email, password_hash, full_name, phone, city)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        cursor.execute(insert_q, (
            role_str, user.email, password_hash,
            user.full_name, user.phone, user.city
        ))
        conn.commit()

        user_id = cursor.lastrowid
        return {"message": "User registered successfully", "user_id": user_id}

    except HTTPException:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.exception(f"Registration failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

@app.post("/auth/login")
def login(credentials: UserLogin):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")

    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM Users WHERE email=%s", (credentials.email,))
        user = cursor.fetchone()
        if not user:
            raise HTTPException(status_code=401, detail="Invalid credentials")

        if not verify_password(credentials.password, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid credentials")

        token = create_jwt_token({
            "user_id": user["user_id"],
            "email": user["email"],
            "role": user["role"]
        })
        del user["password_hash"]
        return {"access_token": token, "token_type": "bearer", "user": user}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Login failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

# ----------------------------
# Rooms Endpoints
# ----------------------------
@app.get("/rooms")
def get_rooms():
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM Rooms ORDER BY room_type")
        rooms = cursor.fetchall()
        return rooms
    except Exception as e:
        logger.exception("Failed fetching rooms")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

@app.get("/rooms/{room_id}")
def get_room(room_id: int):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute("SELECT * FROM Rooms WHERE room_id=%s", (room_id,))
        room = cursor.fetchone()
        if not room:
            raise HTTPException(status_code=404, detail="Room not found")
        return room
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed fetching room")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

@app.post("/rooms")
def add_room(room: RoomType, current_user: dict = Depends(require_role(["ADMIN"]))):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor()
    try:
        # Check if room type already exists
        cursor.execute("SELECT room_id FROM Rooms WHERE room_type=%s", (room.room_type,))
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="Room type already exists")

        # Validate available_rooms <= total_rooms
        if room.available_rooms > room.total_rooms:
            raise HTTPException(status_code=400, detail="Available rooms cannot exceed total rooms")

        insert_q = """
            INSERT INTO Rooms (room_type, total_rooms, available_rooms, price)
            VALUES (%s, %s, %s, %s)
        """
        cursor.execute(insert_q, (
            room.room_type, room.total_rooms, room.available_rooms, room.price
        ))
        conn.commit()
        return {"message": "Room added", "room_id": cursor.lastrowid}
    except HTTPException:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.exception("Failed adding room")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

# ----------------------------
# Bookings Endpoints with Enhanced ML Integration
# ----------------------------
@app.get("/bookings")
def get_user_bookings(current_user: dict = Depends(get_current_user)):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)
    try:
        query = """
            SELECT b.*, r.room_type, r.price
            FROM Bookings b
            JOIN Rooms r ON b.room_id = r.room_id
            WHERE b.user_id = %s
            ORDER BY b.arrival_date DESC
        """
        cursor.execute(query, (current_user["user_id"],))
        bookings = cursor.fetchall()
        
        # Add risk level classification for each booking
        for booking in bookings:
            if booking.get('cancellation_prediction'):
                risk = float(booking['cancellation_prediction'])
                if risk >= 0.7:
                    booking['risk_level'] = 'HIGH'
                elif risk >= 0.4:
                    booking['risk_level'] = 'MEDIUM'
                else:
                    booking['risk_level'] = 'LOW'
            else:
                booking['risk_level'] = 'UNKNOWN'
        
        return bookings
    except Exception as e:
        logger.exception("Failed fetching user bookings")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

# ======================
# ADMIN: Get All Bookings
# ======================
@app.get("/admin/bookings")
def get_all_bookings(current_user: dict = Depends(require_role(["ADMIN"]))):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)
    try:
        query = """
            SELECT b.*, r.room_type, r.price, u.email, u.full_name
            FROM Bookings b
            JOIN Rooms r ON b.room_id = r.room_id
            JOIN Users u ON b.user_id = u.user_id
            ORDER BY b.arrival_date DESC
        """
        cursor.execute(query)
        bookings = cursor.fetchall()

        # Run ML prediction for each booking (admin-only)
        for booking in bookings:
            try:
                booking_data = {
                    "lead_time": booking["lead_time"],
                    "arrival_month": booking["arrival_month"],
                    "no_of_weekend_nights": booking["no_of_weekend_nights"],
                    "no_of_week_nights": booking["no_of_week_nights"],
                    "type_of_meal_plan": booking["type_of_meal_plan"],
                    "no_of_adults": booking["no_of_adults"],
                    "no_of_children": booking["no_of_children"],
                    "room_type_reserved": booking["room_type_reserved"],
                    "market_segment_type": booking["market_segment_type"],
                    "repeated_guest": booking["repeated_guest"],
                    "no_of_previous_cancellations": booking["no_of_previous_cancellations"],
                    "no_of_special_requests": booking["no_of_special_requests"],
                    "avg_price_per_room": float(booking["avg_price_per_room"])
                }

                risk = predict_cancellation_probability(booking_data, ML_MODEL_PATH)
                booking["cancellation_prediction"] = round(risk, 4)

                if risk >= 0.7:
                    booking["risk_level"] = "HIGH"
                elif risk >= 0.4:
                    booking["risk_level"] = "MEDIUM"
                else:
                    booking["risk_level"] = "LOW"

            except Exception as e:
                logger.warning(f"Prediction failed for booking {booking['booking_id']}: {e}")
                booking["cancellation_prediction"] = None
                booking["risk_level"] = "UNKNOWN"

        return bookings
    except Exception as e:
        logger.exception("Failed fetching all bookings")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)


# =======================
# CUSTOMER: Create Booking
# =======================
@app.post("/bookings")
def create_booking(booking: BookingCreate, background_tasks: BackgroundTasks, current_user: dict = Depends(get_current_user)):
    if booking.departure_date <= booking.arrival_date:
        raise HTTPException(status_code=400, detail="Departure date must be after arrival date")

    if booking.arrival_date < date.today():
        raise HTTPException(status_code=400, detail="Cannot book for past dates")

    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        # Check duplicate booking
        cursor.execute("""
            SELECT booking_id FROM Bookings
            WHERE user_id=%s AND room_id=%s AND arrival_date=%s AND status='Active'
        """, (current_user["user_id"], booking.room_id, booking.arrival_date))

        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="You already have an active booking for this room on this date")

        # Fetch room
        cursor.execute("SELECT * FROM Rooms WHERE room_id=%s", (booking.room_id,))
        room = cursor.fetchone()
        if not room:
            raise HTTPException(status_code=404, detail="Room not found")

        # Check availability
        if room["available_rooms"] <= 0:
            cursor.execute("""
                INSERT INTO Overbooking (booking_id, status)
                SELECT %s, 'Pending' WHERE NOT EXISTS (
                    SELECT 1 FROM Overbooking WHERE booking_id = %s
                )
            """, (booking.room_id, booking.room_id))
            raise HTTPException(status_code=400, detail="No rooms available")

        # Occupancy validation
        total_guests = booking.no_of_adults + booking.no_of_children
        if total_guests > ROOM_DEFAULT_MAX_OCCUPANCY:
            raise HTTPException(
                status_code=400,
                detail=f"Total guests ({total_guests}) exceed room capacity ({ROOM_DEFAULT_MAX_OCCUPANCY})"
            )

        # Calculate booking features
        today = date.today()
        lead_time = max(0, (booking.arrival_date - today).days)
        stay_duration = (booking.departure_date - booking.arrival_date).days

        no_of_week_nights, no_of_weekend_nights = 0, 0
        current_date = booking.arrival_date
        for _ in range(stay_duration):
            if current_date.weekday() < 5:
                no_of_week_nights += 1
            else:
                no_of_weekend_nights += 1
            current_date += timedelta(days=1)

        cursor.execute("SELECT booking_id FROM Bookings WHERE user_id=%s AND status='Completed'", (current_user["user_id"],))
        repeated_guest = bool(cursor.fetchone())

        cursor.execute("SELECT COUNT(*) AS cnt FROM Bookings WHERE user_id=%s AND status='Cancelled'", (current_user["user_id"],))
        prev_cancel_res = cursor.fetchone()
        no_of_previous_cancellations = int(prev_cancel_res["cnt"]) if prev_cancel_res else 0

        # Insert booking (NO prediction stored here)
        insert_q = """
            INSERT INTO Bookings
            (user_id, room_id, lead_time, market_segment_type, no_of_children, no_of_adults,
             arrival_date, arrival_month, no_of_previous_cancellations, room_type_reserved,
             no_of_week_nights, no_of_weekend_nights, repeated_guest, type_of_meal_plan,
             no_of_special_requests, avg_price_per_room, status)
            VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        values = (
            current_user["user_id"], booking.room_id, lead_time,
            booking.market_segment_type.value if booking.market_segment_type else "Online",
            booking.no_of_children, booking.no_of_adults,
            booking.arrival_date, booking.arrival_date.month,
            no_of_previous_cancellations, room["room_type"],
            no_of_week_nights, no_of_weekend_nights,
            1 if repeated_guest else 0,
            booking.type_of_meal_plan.value if booking.type_of_meal_plan else "BB",
            booking.no_of_special_requests, float(room["price"]),
            "Active"
        )
        cursor.execute(insert_q, values)
        booking_id = cursor.lastrowid

        cursor.execute("UPDATE Rooms SET available_rooms = available_rooms - 1 WHERE room_id = %s", (booking.room_id,))
        conn.commit()

        return {
            "message": "Booking created successfully",
            "booking_id": booking_id,
            "total_cost": float(room["price"]) * stay_duration
        }

    except HTTPException:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.exception("Failed creating booking")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)


# ----------------------------
# ML-Specific Endpoints
# ----------------------------
@app.get("/ml/predict/{booking_id}", response_model=PredictionResult)
def get_booking_prediction(booking_id: int, current_user: dict = Depends(get_current_user)):
    """Get ML prediction for a specific booking"""
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)
    
    try:
        # Get booking details
        query = """
            SELECT b.*, r.room_type 
            FROM Bookings b 
            JOIN Rooms r ON b.room_id = r.room_id 
            WHERE b.booking_id = %s
        """
        
        # Check if user owns booking or is admin
        if current_user.get("role") != "ADMIN":
            query += " AND b.user_id = %s"
            cursor.execute(query, (booking_id, current_user["user_id"]))
        else:
            cursor.execute(query, (booking_id,))
        
        booking = cursor.fetchone()
        if not booking:
            raise HTTPException(status_code=404, detail="Booking not found")
        
        # Prepare data for prediction
        booking_data = {
            "lead_time": booking["lead_time"],
            "market_segment_type": booking["market_segment_type"],
            "no_of_children": booking["no_of_children"],
            "no_of_adults": booking["no_of_adults"],
            "arrival_month": booking["arrival_month"],
            "no_of_previous_cancellations": booking["no_of_previous_cancellations"],
            "room_type_reserved": booking["room_type_reserved"],
            "no_of_week_nights": booking["no_of_week_nights"],
            "no_of_weekend_nights": booking["no_of_weekend_nights"],
            "repeated_guest": booking["repeated_guest"],
            "type_of_meal_plan": booking["type_of_meal_plan"],
            "no_of_special_requests": booking["no_of_special_requests"],
            "avg_price_per_room": float(booking["avg_price_per_room"])
        }
        
        # Get fresh prediction
        try:
            probability = predict_cancellation_probability(booking_data, ML_MODEL_PATH)
        except Exception as e:
            logger.error(f"ML prediction failed: {e}")
            probability = float(booking.get("cancellation_prediction", 0.5))
        
        # Determine risk level
        if probability >= 0.7:
            risk_level = "HIGH"
        elif probability >= 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        # Analyze contributing factors
        factors = {
            "lead_time_impact": "High" if booking["lead_time"] > 30 else "Low",
            "repeat_customer": "Yes" if booking["repeated_guest"] else "No",
            "previous_cancellations": booking["no_of_previous_cancellations"],
            "special_requests": booking["no_of_special_requests"],
            "guest_count": booking["no_of_adults"] + booking["no_of_children"],
            "season": "Peak" if booking["arrival_month"] in [6, 7, 8, 12] else "Regular"
        }
        
        return PredictionResult(
            booking_id=booking_id,
            cancellation_probability=round(probability, 4),
            risk_level=risk_level,
            factors=factors
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed getting prediction")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

@app.post("/ml/retrain")
def retrain_ml_model(current_user: dict = Depends(require_role(["ADMIN"]))):
    """Retrain the ML model with current database data"""
    try:
        success = train_model_from_database(DB_CONFIG, ML_MODEL_PATH)
        if success:
            # Reinitialize global predictor with new model
            global ml_predictor
            ml_predictor = get_predictor_instance(ML_MODEL_PATH, DB_CONFIG)
            
            return {
                "message": "Model retrained successfully",
                "model_path": ML_MODEL_PATH,
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            raise HTTPException(status_code=500, detail="Model retraining failed")
    except Exception as e:
        logger.exception("Failed retraining model")
        raise HTTPException(status_code=500, detail=f"Model retraining failed: {str(e)}")

@app.get("/ml/model-info")
def get_model_info(current_user: dict = Depends(require_role(["ADMIN"]))):
    """Get information about the current ML model"""
    try:
        if ml_predictor and ml_predictor.model:
            return {
                "model_loaded": True,
                "model_path": ML_MODEL_PATH,
                "selected_features": ml_predictor.selected_features,
                "model_type": type(ml_predictor.model).__name__,
                "feature_count": len(ml_predictor.selected_features) if ml_predictor.selected_features else 0
            }
        else:
            return {
                "model_loaded": False,
                "model_path": ML_MODEL_PATH,
                "message": "Model not loaded. Consider retraining."
            }
    except Exception as e:
        logger.exception("Failed getting model info")
        raise HTTPException(status_code=500, detail="Internal server error")

# ----------------------------
# Analytics Endpoints (Enhanced)
# ----------------------------
@app.get("/admin/analytics/overview")
def get_booking_analytics(current_user: dict = Depends(require_role(["ADMIN"]))):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        # Overall statistics
        cursor.execute("SELECT COUNT(*) as total_bookings FROM Bookings")
        total_bookings = cursor.fetchone()["total_bookings"]

        cursor.execute("SELECT COUNT(*) as active_bookings FROM Bookings WHERE status='Active'")
        active_bookings = cursor.fetchone()["active_bookings"]

        cursor.execute("SELECT COUNT(*) as cancelled_bookings FROM Bookings WHERE status='Cancelled'")
        cancelled_bookings = cursor.fetchone()["cancelled_bookings"]

        cursor.execute("SELECT AVG(cancellation_prediction) as avg_cancel_risk FROM Bookings WHERE status='Active'")
        avg_cancel_risk = cursor.fetchone()["avg_cancel_risk"] or 0

        # Risk level distribution
        cursor.execute("""
            SELECT 
                SUM(CASE WHEN cancellation_prediction >= 0.7 THEN 1 ELSE 0 END) as high_risk,
                SUM(CASE WHEN cancellation_prediction >= 0.4 AND cancellation_prediction < 0.7 THEN 1 ELSE 0 END) as medium_risk,
                SUM(CASE WHEN cancellation_prediction < 0.4 THEN 1 ELSE 0 END) as low_risk
            FROM Bookings WHERE status='Active'
        """)
        risk_distribution = cursor.fetchone()

        cursor.execute("SELECT COUNT(*) as total_users FROM Users WHERE role='USER'")
        total_users = cursor.fetchone()["total_users"]

        cursor.execute("SELECT SUM(total_rooms) as total_rooms, SUM(available_rooms) as available_rooms FROM Rooms")
        room_stats = cursor.fetchone()

        occupancy_rate = 0
        if room_stats["total_rooms"] and room_stats["total_rooms"] > 0:
            occupancy_rate = ((room_stats["total_rooms"] - room_stats["available_rooms"]) / room_stats["total_rooms"]) * 100

        # ML model accuracy (based on recent predictions vs actual outcomes)
        cursor.execute("""
            SELECT 
                AVG(CASE 
                    WHEN (cancellation_prediction > 0.5 AND status = 'Cancelled') OR 
                         (cancellation_prediction <= 0.5 AND status = 'Completed') 
                    THEN 1 ELSE 0 END) as model_accuracy
            FROM Bookings 
            WHERE status IN ('Cancelled', 'Completed') AND cancellation_prediction IS NOT NULL
        """)
        model_accuracy = cursor.fetchone()["model_accuracy"] or 0

        return {
            "total_bookings": total_bookings,
            "active_bookings": active_bookings,
            "cancelled_bookings": cancelled_bookings,
            "cancellation_rate": (cancelled_bookings / max(total_bookings, 1)) * 100,
            "average_cancellation_risk": round(float(avg_cancel_risk), 4),
            "risk_distribution": {
                "high_risk": risk_distribution["high_risk"] or 0,
                "medium_risk": risk_distribution["medium_risk"] or 0,
                "low_risk": risk_distribution["low_risk"] or 0
            },
            "total_users": total_users,
            "occupancy_rate": round(occupancy_rate, 2),
            "total_rooms": room_stats["total_rooms"] or 0,
            "available_rooms": room_stats["available_rooms"] or 0,
            "ml_model_accuracy": round(float(model_accuracy) * 100, 2) if model_accuracy else 0
        }

    except Exception as e:
        logger.exception("Failed fetching analytics")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

@app.get("/admin/analytics/high-risk-bookings")
def get_high_risk_bookings(risk_threshold: float = 0.7, current_user: dict = Depends(require_role(["ADMIN"]))):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        query = """
            SELECT b.*, r.room_type, u.email, u.full_name
            FROM Bookings b
            JOIN Rooms r ON b.room_id = r.room_id
            JOIN Users u ON b.user_id = u.user_id
            WHERE b.status = 'Active' AND b.cancellation_prediction >= %s
            ORDER BY b.cancellation_prediction DESC
        """
        cursor.execute(query, (risk_threshold,))
        high_risk_bookings = cursor.fetchall()

        # Add additional analysis
        for booking in high_risk_bookings:
            booking['risk_level'] = 'HIGH'
            booking['days_until_arrival'] = (booking['arrival_date'] - date.today()).days if booking['arrival_date'] > date.today() else 0

        return {
            "risk_threshold": risk_threshold,
            "high_risk_bookings": high_risk_bookings,
            "count": len(high_risk_bookings)
        }

    except Exception as e:
        logger.exception("Failed fetching high-risk bookings")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

@app.get("/admin/analytics/prediction-accuracy")
def get_prediction_accuracy(current_user: dict = Depends(require_role(["ADMIN"]))):
    """Analyze ML model prediction accuracy"""
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        # Overall accuracy
        cursor.execute("""
            SELECT 
                COUNT(*) as total_predictions,
                SUM(CASE 
                    WHEN (cancellation_prediction > 0.5 AND status = 'Cancelled') OR 
                         (cancellation_prediction <= 0.5 AND status = 'Completed') 
                    THEN 1 ELSE 0 END) as correct_predictions,
                SUM(CASE WHEN status = 'Cancelled' THEN 1 ELSE 0 END) as actual_cancellations,
                SUM(CASE WHEN cancellation_prediction > 0.5 THEN 1 ELSE 0 END) as predicted_cancellations
            FROM Bookings 
            WHERE status IN ('Cancelled', 'Completed') AND cancellation_prediction IS NOT NULL
        """)
        accuracy_stats = cursor.fetchone()

        if accuracy_stats["total_predictions"] == 0:
            return {"message": "No completed bookings with predictions found"}

        accuracy = (accuracy_stats["correct_predictions"] / accuracy_stats["total_predictions"]) * 100
        
        # Precision and Recall for cancellations
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        
        cursor.execute("""
            SELECT cancellation_prediction, status 
            FROM Bookings 
            WHERE status IN ('Cancelled', 'Completed') AND cancellation_prediction IS NOT NULL
        """)
        
        for row in cursor.fetchall():
            predicted_cancel = row['cancellation_prediction'] > 0.5
            actual_cancel = row['status'] == 'Cancelled'
            
            if predicted_cancel and actual_cancel:
                true_positives += 1
            elif predicted_cancel and not actual_cancel:
                false_positives += 1
            elif not predicted_cancel and actual_cancel:
                false_negatives += 1

        precision = (true_positives / max(true_positives + false_positives, 1)) * 100
        recall = (true_positives / max(true_positives + false_negatives, 1)) * 100
        f1_score = 2 * (precision * recall) / max(precision + recall, 1) if (precision + recall) > 0 else 0

        return {
            "total_predictions": accuracy_stats["total_predictions"],
            "accuracy": round(accuracy, 2),
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1_score": round(f1_score, 2),
            "actual_cancellation_rate": round((accuracy_stats["actual_cancellations"] / accuracy_stats["total_predictions"]) * 100, 2),
            "predicted_cancellation_rate": round((accuracy_stats["predicted_cancellations"] / accuracy_stats["total_predictions"]) * 100, 2)
        }

    except Exception as e:
        logger.exception("Failed calculating prediction accuracy")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

# ----------------------------
# Booking Update with ML Re-prediction
# ----------------------------
@app.put("/bookings/{booking_id}")
def update_booking(booking_id: int, booking_update: BookingUpdate, current_user: dict = Depends(get_current_user)):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        # Check if booking exists and belongs to user (or user is admin)
        if current_user.get("role") == "ADMIN":
            cursor.execute("SELECT * FROM Bookings WHERE booking_id=%s", (booking_id,))
        else:
            cursor.execute("SELECT * FROM Bookings WHERE booking_id=%s AND user_id=%s", (booking_id, current_user["user_id"]))

        booking = cursor.fetchone()
        if not booking:
            raise HTTPException(status_code=404, detail="Booking not found")

        # Build update query
        update_fields = []
        update_values = []

        if booking_update.status is not None:
            # Handle status changes
            old_status = booking["status"]
            new_status = booking_update.status.value

            if old_status == "Cancelled" and new_status != "Cancelled":
                raise HTTPException(status_code=400, detail="Cannot change status of cancelled booking")

            # If cancelling, add to history and free up room
            if new_status == "Cancelled" and old_status != "Cancelled":
                cursor.execute("""
                    INSERT INTO History (user_id, booking_id)
                    VALUES (%s, %s)
                """, (booking["user_id"], booking_id))

                cursor.execute("""
                    UPDATE Rooms SET available_rooms = available_rooms + 1
                    WHERE room_id = %s
                """, (booking["room_id"],))

                # Update user's cancellation count for future predictions
                cursor.execute("""
                    UPDATE Bookings SET no_of_previous_cancellations = no_of_previous_cancellations + 1
                    WHERE user_id = %s AND status = 'Active' AND booking_id != %s
                """, (booking["user_id"], booking_id))

            update_fields.append("status = %s")
            update_values.append(new_status)

        if booking_update.no_of_special_requests is not None:
            update_fields.append("no_of_special_requests = %s")
            update_values.append(booking_update.no_of_special_requests)

        if booking_update.type_of_meal_plan is not None:
            update_fields.append("type_of_meal_plan = %s")
            update_values.append(booking_update.type_of_meal_plan.value)

        if not update_fields:
            raise HTTPException(status_code=400, detail="No fields to update")

        # If special requests or meal plan changed, recalculate prediction
        if booking_update.no_of_special_requests is not None or booking_update.type_of_meal_plan is not None:
            # Get updated booking data for re-prediction
            updated_booking_data = {
                "lead_time": booking["lead_time"],
                "market_segment_type": booking["market_segment_type"],
                "no_of_children": booking["no_of_children"],
                "no_of_adults": booking["no_of_adults"],
                "arrival_month": booking["arrival_month"],
                "no_of_previous_cancellations": booking["no_of_previous_cancellations"],
                "room_type_reserved": booking["room_type_reserved"],
                "no_of_week_nights": booking["no_of_week_nights"],
                "no_of_weekend_nights": booking["no_of_weekend_nights"],
                "repeated_guest": booking["repeated_guest"],
                "type_of_meal_plan": booking_update.type_of_meal_plan.value if booking_update.type_of_meal_plan else booking["type_of_meal_plan"],
                "no_of_special_requests": booking_update.no_of_special_requests if booking_update.no_of_special_requests is not None else booking["no_of_special_requests"],
                "avg_price_per_room": float(booking["avg_price_per_room"])
            }

            try:
                new_prediction = predict_cancellation_probability(updated_booking_data, ML_MODEL_PATH)
                update_fields.append("cancellation_prediction = %s")
                update_values.append(new_prediction)
                
                # Update predictions table
                cursor.execute("""
                    INSERT INTO Predictions (booking_id, cancellation_probability, prediction_value)
                    VALUES (%s, %s, %s)
                """, (booking_id, new_prediction, "Yes" if new_prediction > 0.5 else "No"))
                
            except Exception as e:
                logger.warning(f"Failed to recalculate prediction: {e}")

        update_values.append(booking_id)
        update_q = f"UPDATE Bookings SET {', '.join(update_fields)} WHERE booking_id = %s"
        cursor.execute(update_q, update_values)
        conn.commit()

        return {"message": "Booking updated successfully"}

    except HTTPException:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.exception("Failed updating booking")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

# ----------------------------
# Additional Utility Routes
# ----------------------------
@app.get("/rooms/availability")
def check_room_availability(arrival_date: date, departure_date: date):
    if departure_date <= arrival_date:
        raise HTTPException(status_code=400, detail="Departure date must be after arrival date")

    if arrival_date < date.today():
        raise HTTPException(status_code=400, detail="Cannot check availability for past dates")

    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        # Get rooms with current availability
        cursor.execute("SELECT * FROM Rooms WHERE available_rooms > 0 ORDER BY price")
        available_rooms = cursor.fetchall()

        stay_duration = (departure_date - arrival_date).days

        for room in available_rooms:
            room["total_cost"] = float(room["price"]) * stay_duration
            room["cost_per_night"] = float(room["price"])

        return {
            "arrival_date": arrival_date,
            "departure_date": departure_date,
            "stay_duration": stay_duration,
            "available_rooms": available_rooms
        }

    except Exception as e:
        logger.exception("Failed checking room availability")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

# ----------------------------
# Overbooking Management
# ----------------------------
@app.get("/admin/overbooking")
def get_overbooking_issues(current_user: dict = Depends(require_role(["ADMIN"]))):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        query = """
            SELECT o.*, b.arrival_date, b.room_type_reserved, u.email, u.full_name
            FROM Overbooking o
            LEFT JOIN Bookings b ON o.booking_id = b.booking_id
            LEFT JOIN Users u ON b.user_id = u.user_id
            WHERE o.status = 'Pending'
            ORDER BY o.created_at DESC
        """
        cursor.execute(query)
        overbooking_issues = cursor.fetchall()

        return {
            "overbooking_issues": overbooking_issues,
            "count": len(overbooking_issues)
        }

    except Exception as e:
        logger.exception("Failed fetching overbooking issues")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

@app.put("/admin/overbooking/{overbooking_id}/resolve")
def resolve_overbooking(overbooking_id: int, current_user: dict = Depends(require_role(["ADMIN"]))):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        # Check if overbooking issue exists
        cursor.execute("SELECT * FROM Overbooking WHERE overbooking_id=%s", (overbooking_id,))
        overbooking = cursor.fetchone()
        if not overbooking:
            raise HTTPException(status_code=404, detail="Overbooking issue not found")

        if overbooking["status"] == "Resolved":
            raise HTTPException(status_code=400, detail="Overbooking issue already resolved")

        # Mark as resolved
        cursor.execute("""
            UPDATE Overbooking SET status = 'Resolved'
            WHERE overbooking_id = %s
        """, (overbooking_id,))

        conn.commit()
        return {"message": "Overbooking issue resolved successfully"}

    except HTTPException:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.exception("Failed resolving overbooking issue")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

# ----------------------------
# History Management
# ----------------------------
@app.get("/admin/history")
def get_cancellation_history(current_user: dict = Depends(require_role(["ADMIN"]))):
    conn = get_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")
    cursor = conn.cursor(dictionary=True)

    try:
        query = """
            SELECT h.*, b.arrival_date, b.room_type_reserved, b.cancellation_prediction,
                   u.email, u.full_name
            FROM History h
            JOIN Bookings b ON h.booking_id = b.booking_id
            JOIN Users u ON h.user_id = u.user_id
            ORDER BY h.cancellation_date DESC
            LIMIT 100
        """
        cursor.execute(query)
        history = cursor.fetchall()

        # Add prediction accuracy for each cancelled booking
        for record in history:
            if record['cancellation_prediction']:
                was_predicted_to_cancel = record['cancellation_prediction'] > 0.5
                record['prediction_was_correct'] = was_predicted_to_cancel
                record['prediction_confidence'] = 'High' if record['cancellation_prediction'] > 0.7 else 'Medium' if record['cancellation_prediction'] > 0.4 else 'Low'
            else:
                record['prediction_was_correct'] = None
                record['prediction_confidence'] = 'Unknown'

        return {
            "cancellation_history": history,
            "count": len(history)
        }

    except Exception as e:
        logger.exception("Failed fetching cancellation history")
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        close_conn_cursor(conn, cursor)

# ----------------------------
# Root & Health Check
# ----------------------------
@app.get("/")
def root():
    return {
        "message": "Hotel Booking API with ML Predictions is running",
        "version": "2.0.0",
        "status": "healthy",
        "ml_model_loaded": ml_predictor is not None and ml_predictor.model is not None
    }

@app.get("/health")
def health():
    conn = get_connection()
    db_ok = True
    error_msg = None

    if not conn:
        db_ok = False
        error_msg = "Database connection failed"
    else:
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
        except Exception as e:
            db_ok = False
            error_msg = str(e)
        finally:
            close_conn_cursor(conn, cursor)

    return {
        "status": "healthy" if db_ok else "unhealthy",
        "database": "connected" if db_ok else "disconnected",
        "ml_model": "loaded" if (ml_predictor and ml_predictor.model) else "not_loaded",
        "timestamp": datetime.utcnow().isoformat(),
        "error": error_msg if not db_ok else None
    }

# ----------------------------
# Error Handlers
# ----------------------------
@app.exception_handler(mysql.connector.Error)
async def mysql_exception_handler(request, exc):
    logger.error(f"MySQL error: {exc}")
    return HTTPException(
        status_code=500,
        detail="Database error occurred"
    )

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    logger.error(f"Value error: {exc}")
    return HTTPException(
        status_code=400,
        detail=str(exc)
    )

# ----------------------------
# Database Initialization (if needed)
# ----------------------------
def init_database():
    """Initialize database tables if they don't exist"""
    conn = get_connection()
    if not conn:
        logger.error("Cannot initialize database - connection failed")
        return

    cursor = conn.cursor()
    try:
        # Check if tables exist, create if they don't
        cursor.execute("SHOW TABLES LIKE 'Users'")
        if not cursor.fetchone():
            logger.info("Creating database tables...")
            # Add your table creation SQL here if needed
            # This would include all the CREATE TABLE statements from your schema
            
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
    finally:
        close_conn_cursor(conn, cursor)

# ----------------------------
# Run Application
# ----------------------------
if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("Hotel Booking System with ML Predictions")
    logger.info("=" * 60)
    logger.info("Starting FastAPI server...")
    logger.info(f"Database: {DB_HOST}:{DB_NAME}")
    logger.info(f"ML Model: {ML_MODEL_PATH}")
    logger.info(f"ML Model Loaded: {ml_predictor is not None and ml_predictor.model is not None}")
    logger.info("API will be available at:")
    logger.info("  Main API: http://localhost:8000")
    logger.info("  Documentation: http://localhost:8000/docs")
    logger.info("  Health Check: http://localhost:8000/health")
    logger.info("=" * 60)
    
    # Initialize database if needed
    init_database()
    
    # Run the application
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )