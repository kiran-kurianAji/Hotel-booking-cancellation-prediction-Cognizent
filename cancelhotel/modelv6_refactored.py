# modelv6_refactored.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, classification_report, confusion_matrix
from scipy.stats import randint
import warnings
import pickle
import os
import joblib
import sys
import mysql.connector
from typing import Dict, Any, List, Optional, Tuple
import logging

# Suppress all warnings for a cleaner output, especially from LightGBM
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLCancellationPredictor:
    """
    A class to load a pre-trained ML model and make cancellation predictions.
    Also contains methods for training and saving the model using data from database.
    """
    def __init__(self, model_path: str = "cancellation_model.pkl", db_config: Optional[Dict] = None):
        self.model = None
        self.selected_features = None
        self.label_encoders = {}
        self.model_path = model_path
        self.db_config = db_config
        
        if os.path.exists(model_path):
            self.load_model(model_path)
        else:
            logger.warning(f"Model file not found at {model_path}. Model needs to be trained or path corrected.")

    def get_db_connection(self):
        """Create database connection using provided config"""
        if not self.db_config:
            raise ValueError("Database configuration not provided")
        
        try:
            conn = mysql.connector.connect(**self.db_config)
            return conn
        except mysql.connector.Error as e:
            logger.error(f"Database connection error: {e}")
            return None

    def load_data_from_csv(self, file_path: str) -> pd.DataFrame:
        """Loads data from a CSV file and performs initial cleaning."""
        logger.info(f"Loading data from: {file_path}")
        data = pd.read_csv(file_path)
        
        # Drop irrelevant columns
        if 'Booking_ID' in data.columns:
            data.drop(columns=['Booking_ID'], inplace=True)
        
        # Remove duplicate rows
        data.drop_duplicates(inplace=True)
        logger.info(f"Data loaded successfully with {data.shape[0]} rows and {data.shape[1]} columns.")
        return data

    def load_data_from_database(self, include_active_bookings: bool = False) -> pd.DataFrame:
        """
        Loads booking data from the database for training or prediction.
        
        Args:
            include_active_bookings: If True, includes Active bookings. 
                                   If False, only includes Completed/Cancelled bookings for training.
        """
        conn = self.get_db_connection()
        if not conn:
            raise Exception("Failed to connect to database")
        
        try:
            if include_active_bookings:
                # For prediction on active bookings
                query = """
                SELECT 
                    booking_id,
                    user_id,
                    lead_time,
                    market_segment_type,
                    no_of_children,
                    no_of_adults,
                    arrival_month,
                    no_of_previous_cancellations,
                    room_type_reserved,
                    no_of_week_nights,
                    no_of_weekend_nights,
                    repeated_guest,
                    type_of_meal_plan,
                    no_of_special_requests,
                    avg_price_per_room,
                    status,
                    CASE 
                        WHEN status = 'Cancelled' THEN 'Canceled'
                        WHEN status = 'Completed' THEN 'Not_Canceled' 
                        ELSE 'Active'
                    END as booking_status
                FROM Bookings 
                WHERE status IN ('Active', 'Cancelled', 'Completed')
                """
            else:
                # For training (only completed/cancelled bookings)
                query = """
                SELECT 
                    booking_id,
                    user_id,
                    lead_time,
                    market_segment_type,
                    no_of_children,
                    no_of_adults,
                    arrival_month,
                    no_of_previous_cancellations,
                    room_type_reserved,
                    no_of_week_nights,
                    no_of_weekend_nights,
                    repeated_guest,
                    type_of_meal_plan,
                    no_of_special_requests,
                    avg_price_per_room,
                    status,
                    CASE 
                        WHEN status = 'Cancelled' THEN 'Canceled'
                        WHEN status = 'Completed' THEN 'Not_Canceled'
                    END as booking_status
                FROM Bookings 
                WHERE status IN ('Cancelled', 'Completed')
                """
            
            df = pd.read_sql(query, conn)
            logger.info(f"Loaded {len(df)} records from database")
            
            # Handle missing values
            df = df.fillna({
                'market_segment_type': 'Online',
                'type_of_meal_plan': 'BB',
                'room_type_reserved': 'Unknown',
                'lead_time': 0,
                'no_of_previous_cancellations': 0,
                'no_of_special_requests': 0,
                'repeated_guest': 0
            })
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading data from database: {e}")
            raise
        finally:
            if conn:
                conn.close()

    def preprocess_data(self, data: pd.DataFrame, is_training: bool = True):
        """
        Handles preprocessing steps including encoding, skewness correction, and
        class imbalance handling.
        """
        logger.info("Starting data preprocessing...")
        
        # Remove rows where booking_status is 'Active' for training
        if is_training and 'booking_status' in data.columns:
            data = data[data['booking_status'].isin(['Canceled', 'Not_Canceled'])].copy()
        
        if 'booking_status' not in data.columns:
            # For prediction, we don't have the target variable
            X = data.copy()
            Y = None
        else:
            X = data.drop(columns=['booking_status', 'booking_id', 'user_id', 'status'], errors='ignore')
            Y = data['booking_status'].copy()

        if Y is not None and is_training:
            # Encode target variable only during training
            if 'booking_status' not in self.label_encoders:
                label_encoder_y = LabelEncoder()
                Y_encoded = label_encoder_y.fit_transform(Y)
                self.label_encoders['booking_status'] = label_encoder_y
            else:
                Y_encoded = self.label_encoders['booking_status'].transform(Y)
            logger.info("Target variable 'booking_status' encoded.")
        else:
            Y_encoded = None

        # Identify and encode categorical features
        categorical_features = [feature for feature in X.columns if X[feature].dtype == 'O']
        
        for col in categorical_features:
            if is_training:
                if col not in self.label_encoders:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    X[col] = self.label_encoders[col].transform(X[col].astype(str))
            else:
                # For prediction, handle unseen labels
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    X[col] = X[col].astype(str).apply(
                        lambda x: le.transform([x])[0] if x in le.classes_ else 0
                    )
                else:
                    # If no encoder exists, convert to numeric
                    X[col] = pd.factorize(X[col])[0]
        
        if categorical_features:
            logger.info(f"Categorical features {categorical_features} encoded.")

        # Correct skewness (only for numerical columns)
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        if is_training and len(numerical_cols) > 0:
            skewness = X[numerical_cols].skew()
            for col in numerical_cols:
                if abs(skewness[col]) > 2:  # More conservative threshold
                    X[col] = np.log1p(X[col] - X[col].min() + 1)
            logger.info("Skewness corrected for highly skewed features.")

        if is_training and Y_encoded is not None:
            # Handle class imbalance using SMOTE
            try:
                smote = SMOTE(random_state=42)
                X_resampled, Y_resampled = smote.fit_resample(X, Y_encoded)
                logger.info("Class imbalance handled using SMOTE.")
                return X_resampled, Y_resampled
            except Exception as e:
                logger.warning(f"SMOTE failed: {e}. Using original data.")
                return X, Y_encoded
        
        return X, Y_encoded

    def feature_selection(self, X: pd.DataFrame, Y: pd.Series, extra_features: List[str] = None):
        """
        Selects the top 10 important features and combines them with any extra features provided.
        """
        logger.info("Performing feature selection...")

        # Train Random Forest to rank features
        rf_model_for_features = RandomForestClassifier(n_estimators=50, random_state=42)
        rf_model_for_features.fit(X, Y)
        feature_importances = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_model_for_features.feature_importances_
        })

        # Pick top 10 features
        top_features = feature_importances.sort_values(by="importance", ascending=False)['feature'].head(10).tolist()

        # Combine top 10 features with extra features (if provided), avoiding duplicates
        final_selected_features = set(top_features)
        if extra_features:
            valid_extras = [f for f in extra_features if f in X.columns]
            final_selected_features.update(valid_extras)
            logger.info(f"Extra features added: {valid_extras}")

        self.selected_features = list(final_selected_features)
        logger.info(f"Feature selection complete. Total features selected: {len(self.selected_features)}")

        return X[self.selected_features], Y

    def train_model_from_database(self, extra_features: List[str] = None):
        """
        Train the ML model using data from the database.
        """
        # Load data from database
        raw_data = self.load_data_from_database(include_active_bookings=False)
        
        if len(raw_data) < 50:
            raise ValueError("Insufficient training data. Need at least 50 completed/cancelled bookings.")
        
        # Preprocess data
        X_resampled, Y_resampled = self.preprocess_data(raw_data, is_training=True)
        
        # Define extra features to always include
        if extra_features is None:
            extra_features = [
                'repeated_guest',
                'no_of_previous_cancellations', 
                'no_of_adults',
                'no_of_children',
                'lead_time',
                'arrival_month',
                'no_of_weekend_nights',
                'no_of_week_nights'
            ]
        
        # Perform feature selection
        X_selected, Y_selected = self.feature_selection(X_resampled, Y_resampled, extra_features)
        
        # Split data
        X_train, X_test, Y_train, Y_test = train_test_split(X_selected, Y_selected, test_size=0.2, random_state=42)
        
        # Train and evaluate models
        classifiers = {
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "XGBoost": XGBClassifier(random_state=42, eval_metric='logloss'),
            "LGBM": LGBMClassifier(random_state=42, verbose=-1)
        }
        
        best_score = 0
        best_model = None
        best_model_name = None
        
        for model_name, model in classifiers.items():
            logger.info(f"Training {model_name}...")
            model.fit(X_train, Y_train)
            Y_pred = model.predict(X_test)
            f1 = f1_score(Y_test, Y_pred)
            
            if f1 > best_score:
                best_score = f1
                best_model = model
                best_model_name = model_name
            
            logger.info(f"{model_name} F1 Score: {f1:.4f}")
        
        logger.info(f"Best model: {best_model_name} with F1 Score: {best_score:.4f}")
        
        # Simple hyperparameter tuning for the best model
        if best_model_name == "Random Forest":
            param_dist = {
                'n_estimators': randint(100, 300),
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': randint(2, 6),
                'min_samples_leaf': randint(1, 4)
            }
        elif best_model_name == "XGBoost":
            param_dist = {
                'n_estimators': randint(100, 200),
                'max_depth': randint(3, 7),
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 1.0]
            }
        else:  # LGBM
            param_dist = {
                'n_estimators': randint(100, 200),
                'max_depth': [-1, 10, 20],
                'learning_rate': [0.01, 0.1, 0.2],
                'num_leaves': randint(20, 50)
            }
        
        logger.info(f"Performing hyperparameter tuning for {best_model_name}...")
        random_search = RandomizedSearchCV(
            estimator=best_model,
            param_distributions=param_dist,
            n_iter=5, cv=3, verbose=0,
            random_state=42, scoring='f1'
        )
        
        random_search.fit(X_train, Y_train)
        self.model = random_search.best_estimator_
        
        # Final evaluation
        Y_pred_final = self.model.predict(X_test)
        final_f1 = f1_score(Y_test, Y_pred_final)
        final_accuracy = accuracy_score(Y_test, Y_pred_final)
        
        logger.info(f"Final tuned model performance:")
        logger.info(f"Accuracy: {final_accuracy:.4f}")
        logger.info(f"F1 Score: {final_f1:.4f}")
        logger.info(f"Best parameters: {random_search.best_params_}")
        
        return self.model

    def train_model_from_csv(self, file_path: str, extra_features: List[str] = None):
        """
        Train the ML model using CSV file.
        """
        # Load and preprocess data
        raw_data = self.load_data_from_csv(file_path)
        X_resampled, Y_resampled = self.preprocess_data(raw_data, is_training=True)
        
        # Define extra features to always include
        if extra_features is None:
            extra_features = [
                'repeated_guest',
                'no_of_previous_cancellations',
                'no_of_adults', 
                'no_of_children'
            ]
        
        # Perform feature selection
        X_selected, Y_selected = self.feature_selection(X_resampled, Y_resampled, extra_features)
        
        # Split data
        X_train, X_test, Y_train, Y_test = train_test_split(X_selected, Y_selected, test_size=0.2, random_state=42)
        
        # Train models (same logic as database training)
        return self._train_models(X_train, X_test, Y_train, Y_test)

    def _train_models(self, X_train, X_test, Y_train, Y_test):
        """Helper method for model training logic"""
        classifiers = {
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "XGBoost": XGBClassifier(random_state=42, eval_metric='logloss'),
            "LGBM": LGBMClassifier(random_state=42, verbose=-1)
        }
        
        best_score = 0
        best_model = None
        best_model_name = None
        
        for model_name, model in classifiers.items():
            logger.info(f"Training {model_name}...")
            model.fit(X_train, Y_train)
            Y_pred = model.predict(X_test)
            f1 = f1_score(Y_test, Y_pred)
            
            if f1 > best_score:
                best_score = f1
                best_model = model
                best_model_name = model_name
            
            logger.info(f"{model_name} F1 Score: {f1:.4f}")
        
        self.model = best_model
        return self.model

    def save_model(self, file_path: str = None):
        """Save the trained model and metadata to a file."""
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        if file_path is None:
            file_path = self.model_path
        
        model_data = {
            'model': self.model,
            'selected_features': self.selected_features,
            'label_encoders': self.label_encoders
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {file_path}")

    def load_model(self, file_path: str = None):
        """Load a trained model from a file."""
        if file_path is None:
            file_path = self.model_path
            
        try:
            with open(file_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.selected_features = model_data['selected_features']
            self.label_encoders = model_data['label_encoders']
            
            logger.info(f"Model loaded from {file_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _preprocess_input(self, booking_data: Dict[str, Any]) -> Optional[pd.DataFrame]:
        """
        Preprocesses the input dictionary to match the model's expected format.
        """
        if not self.model or not self.selected_features:
            return None

        # Create a DataFrame from the booking data
        df = pd.DataFrame([booking_data])

        # Handle categorical encoding for prediction input
        for col, encoder in self.label_encoders.items():
            if col in df.columns and col != 'booking_status':
                # Handle unseen labels gracefully
                df[col] = df[col].astype(str).apply(
                    lambda x: encoder.transform([x])[0] if x in encoder.classes_ else 0
                )

        # Ensure the DataFrame has all the necessary columns in the correct order
        processed_df = pd.DataFrame(columns=self.selected_features)
        for feature in self.selected_features:
            if feature in df.columns:
                processed_df[feature] = df[feature]
            else:
                processed_df[feature] = 0  # Default value for missing features
        
        return processed_df

    def predict_cancellation(self, booking_data: Dict[str, Any]) -> float:
        """
        Predicts the cancellation probability for a given booking.
        Returns a probability score (float) between 0.0 and 1.0.
        """
        if not self.model:
            logger.warning("ML model is not loaded. Using fallback prediction.")
            return self.predict_cancellation_fallback(booking_data)

        # Preprocess the data
        processed_df = self._preprocess_input(booking_data)
        if processed_df is None or processed_df.empty:
            logger.warning("Failed to preprocess input data. Using fallback prediction.")
            return self.predict_cancellation_fallback(booking_data)

        # Make prediction
        try:
            # predict_proba returns probabilities for [class_0, class_1]
            # We want the probability of class 1 (cancellation)
            probabilities = self.model.predict_proba(processed_df)[0]
            # Handle both binary and multiclass scenarios
            if len(probabilities) == 2:
                probability = probabilities[1]  # Probability of cancellation
            else:
                probability = 1 - probabilities[0]  # 1 - probability of not cancelling
            
            return float(np.clip(probability, 0.0, 1.0))
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return self.predict_cancellation_fallback(booking_data)

    def predict_cancellation_fallback(self, booking_data: Dict[str, Any]) -> float:
        """
        Fallback prediction method using simple heuristics if ML model fails.
        """
        probability = 0.15
        lead_time = booking_data.get('lead_time', 0)
        
        if lead_time > 90:
            probability += 0.35
        elif lead_time > 30:
            probability += 0.20
        elif lead_time > 7:
            probability += 0.10

        if booking_data.get('no_of_special_requests', 0) > 3:
            probability += 0.15
        elif booking_data.get('no_of_special_requests', 0) > 1:
            probability += 0.05

        total_guests = booking_data.get('no_of_adults', 1) + booking_data.get('no_of_children', 0)
        if total_guests > 4:
            probability -= 0.10

        total_nights = booking_data.get('no_of_weekend_nights', 0) + booking_data.get('no_of_week_nights', 0)
        if total_nights > 0:
            weekend_ratio = (booking_data.get('no_of_weekend_nights', 0) / total_nights)
            if weekend_ratio > 0.5:
                probability -= 0.05

        if booking_data.get('repeated_guest'):
            probability -= 0.15

        if booking_data.get('arrival_month') in [6, 7, 8]:
            probability += 0.10

        segment_risk = {
            'Online': 0.05,
            'Groups': -0.10,
            'Corporate': -0.15,
            'Direct': -0.05,
            'Offline': 0.0
        }
        probability += segment_risk.get(str(booking_data.get('market_segment_type', 'Online')), 0.0)

        return max(0.0, min(0.95, probability))

    def update_model_with_new_data(self):
        """
        Retrain the model with the latest data from database.
        This can be called periodically to improve model performance.
        """
        logger.info("Updating model with new data from database...")
        try:
            self.train_model_from_database()
            self.save_model()
            logger.info("Model updated successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to update model: {e}")
            return False

# Global instance for convenience
_global_predictor_instance = None

def get_predictor_instance(model_path: str = "cancellation_model.pkl", db_config: Optional[Dict] = None) -> MLCancellationPredictor:
    """Get or create global predictor instance"""
    global _global_predictor_instance
    if _global_predictor_instance is None:
        _global_predictor_instance = MLCancellationPredictor(model_path, db_config)
    return _global_predictor_instance

def predict_cancellation_probability(booking_data: Dict[str, Any], model_path: str = "cancellation_model.pkl") -> float:
    """
    Convenience function to predict cancellation probability using a global predictor instance.
    This is the main function that will be imported by main.py
    """
    try:
        predictor = get_predictor_instance(model_path)
        if predictor.model is not None:
            return predictor.predict_cancellation(booking_data)
        else:
            # Fall back to heuristic method if no model is loaded
            return predictor.predict_cancellation_fallback(booking_data)
    except Exception as e:
        logger.error(f"Error in ML prediction, falling back to heuristic: {e}")
        # Create a temporary predictor for fallback if global one failed
        temp_predictor = MLCancellationPredictor()
        return temp_predictor.predict_cancellation_fallback(booking_data)

def train_model_from_database(db_config: Dict, model_path: str = "cancellation_model.pkl") -> bool:
    """
    Train model using database data. Can be called from main.py for retraining.
    """
    try:
        predictor = MLCancellationPredictor(model_path, db_config)
        predictor.train_model_from_database()
        predictor.save_model()
        
        # Update global instance
        global _global_predictor_instance
        _global_predictor_instance = predictor
        
        return True
    except Exception as e:
        logger.error(f"Failed to train model from database: {e}")
        return False

if __name__ == '__main__':
    # This block is for direct execution of modelv6_refactored.py for training/testing purposes.
    
    # Example usage for CSV training
    if len(sys.argv) > 1 and sys.argv[1] == "train_csv":
        file_path = "dataset.csv"
        if not os.path.exists(file_path):
            print(f"Error: Dataset file '{file_path}' not found. Cannot train model.")
            sys.exit(1)

        predictor = MLCancellationPredictor()
        try:
            predictor.train_model_from_csv(file_path)
            predictor.save_model("cancellation_model.pkl")
            print("Model trained and saved successfully!")
        except Exception as e:
            print(f"Training failed: {e}")
            sys.exit(1)
    
    # Example usage for database training
    elif len(sys.argv) > 1 and sys.argv[1] == "train_db":
        db_config = {
            'host': 'localhost',
            'user': 'root', 
            'password': 'your_password',
            'database': 'hotels'
        }
        
        try:
            success = train_model_from_database(db_config)
            if success:
                print("Model trained from database successfully!")
            else:
                print("Model training failed!")
                sys.exit(1)
        except Exception as e:
            print(f"Training failed: {e}")
            sys.exit(1)
    
    # Test prediction
    else:
        print("Testing model with sample data...")
        sample_data = {
            'lead_time': 30,
            'arrival_month': 7,
            'no_of_weekend_nights': 2,
            'no_of_week_nights': 3,
            'type_of_meal_plan': 'BB',
            'no_of_adults': 2,
            'no_of_children': 1,
            'room_type_reserved': 'Deluxe',
            'market_segment_type': 'Online',
            'repeated_guest': 0,
            'no_of_previous_cancellations': 0,
            'no_of_special_requests': 1,
            'avg_price_per_room': 100.0
        }
        
        prediction = predict_cancellation_probability(sample_data)
        print(f"Sample prediction: {prediction:.4f} ({prediction*100:.2f}% cancellation probability)")