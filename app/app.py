from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import os
from datetime import datetime, timedelta
from pytz import timezone
from collections import defaultdict
import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import json
import ast

def get_ist_now():
    """Return current time in IST timezone"""
    ist = timezone('Asia/Kolkata')
    return datetime.now(ist).replace(tzinfo=None)  # Remove timezone info for SQLite compatibility

def clean_for_json(obj):
    import numpy as np
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_for_json(i) for i in obj]
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    else:
        return obj

def safe_parse(data):
    if not data:
        return {}

    # First tried JSON
    try:
        return json.loads(data)
    except Exception:
        pass

    # Tried Python dict string (from str(result))
    try:
        return ast.literal_eval(data)
    except Exception:
        return {}


app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key'  # Change this to a random string in production like AkashSmarty
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///prediction_system.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Database Models
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='user')  # 'user', 'financial', 'energy', 'environmental', 'admin'
    created_at = db.Column(db.DateTime, default=get_ist_now)
    predictions = db.relationship('Prediction', backref='user', lazy=True)

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    prediction_type = db.Column(db.String(20), nullable=False)  # 'loan', 'crypto', 'energy', 'air'
    input_data = db.Column(db.Text, nullable=False)
    result = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=get_ist_now)

class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    prediction_type = db.Column(db.String(20), nullable=True)  # Optional: which feature they're giving feedback on
    rating = db.Column(db.Integer, nullable=False)  # 1-5 star rating
    subject = db.Column(db.String(200), nullable=False)
    message = db.Column(db.Text, nullable=False)
    feedback_type = db.Column(db.String(50), nullable=False, default='general')  # 'bug', 'feature', 'general', 'complaint'
    status = db.Column(db.String(20), nullable=False, default='open')  # 'open', 'in_progress', 'resolved', 'closed'
    admin_response = db.Column(db.Text, nullable=True)
    admin_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)  # Which admin responded
    created_at = db.Column(db.DateTime, default=get_ist_now)
    updated_at = db.Column(db.DateTime, default=get_ist_now, onupdate=get_ist_now)
    
    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref='feedbacks')
    admin = db.relationship('User', foreign_keys=[admin_id])

class EnvironmentalViolation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    reported_by = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    violation_type = db.Column(db.String(50), nullable=False)  # 'air_quality', 'noise', 'water', 'waste'
    severity = db.Column(db.String(20), nullable=False)  # 'low', 'medium', 'high', 'critical'
    location = db.Column(db.String(200), nullable=False)
    latitude = db.Column(db.Float, nullable=True) #optional
    longitude = db.Column(db.Float, nullable=True) #optional
    description = db.Column(db.Text, nullable=False)
    evidence_data = db.Column(db.Text, nullable=True)  # JSON data for measurements, photos, etc.
    status = db.Column(db.String(20), nullable=False, default='reported')  # 'reported', 'investigating', 'resolved', 'dismissed'
    assigned_to = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)  # Environmental officer
    investigation_notes = db.Column(db.Text, nullable=True)
    resolution_notes = db.Column(db.Text, nullable=True)
    reported_at = db.Column(db.DateTime, default=get_ist_now)
    resolved_at = db.Column(db.DateTime, nullable=True)
    
    # Relationships
    reporter = db.relationship('User', foreign_keys=[reported_by], backref='reported_violations')
    officer = db.relationship('User', foreign_keys=[assigned_to])

class Broadcast(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    message = db.Column(db.Text, nullable=False)
    created_by = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=get_ist_now)
    is_active = db.Column(db.Boolean, default=True)
    priority = db.Column(db.String(10), default='normal')  # 'low', 'normal', 'high', 'urgent'
    
    # Relationships
    admin = db.relationship('User', backref='broadcasts_sent')
    reads = db.relationship('BroadcastRead', backref='broadcast', cascade='all, delete-orphan')

class BroadcastRead(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    broadcast_id = db.Column(db.Integer, db.ForeignKey('broadcast.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    read_at = db.Column(db.DateTime, default=get_ist_now)
    
    # Relationships
    user = db.relationship('User', backref='broadcast_reads')
    
    # Ensure unique combination of broadcast and user
    __table_args__ = (db.UniqueConstraint('broadcast_id', 'user_id', name='unique_broadcast_user_read'),)


class CryptoModel:
    def __init__(self, crypto_symbol='BTC'):
        self.crypto_symbol = crypto_symbol
        self.model_path = f'models/{crypto_symbol.lower()}_model.h5'
        self.scaler_path = f'models/{crypto_symbol.lower()}_scaler.pkl'
        self.sequence_length = 60  # Number of previous days' data to use
        self.n_features = 4  # price, volume, market_cap, price_change_24h
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        # Initialize or load the model and scaler
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            self.model = load_model(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
        else:
            # If models don't exist, they'll be created during training
            self.model = None
            self.scaler = MinMaxScaler(feature_range=(0, 1))
    
    def get_historical_data(self, days=365):
        """Fetch historical price data from CoinGecko API"""
        # Map common crypto symbols to their CoinGecko IDs
        symbol_to_id = {
            'BTC': 'bitcoin',
            'ETH': 'ethereum',
            'BNB': 'binancecoin',
            'XRP': 'ripple',
            'ADA': 'cardano',
            'SOL': 'solana',
            'DOT': 'polkadot',
            'DOGE': 'dogecoin',
            'AVAX': 'avalanche-2',
            'LINK': 'chainlink'
        }
        
        # Get the correct ID for the symbol
        crypto_id = symbol_to_id.get(self.crypto_symbol, self.crypto_symbol.lower())
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Convert to Unix timestamps
        from_timestamp = int(start_date.timestamp())
        to_timestamp = int(end_date.timestamp())
        
        # CoinGecko API endpoint for historical data
        url = f"https://api.coingecko.com/api/v3/coins/{crypto_id}/market_chart/range"
        params = {
            'vs_currency': 'inr',
            'from': from_timestamp,
            'to': to_timestamp
        }
        
        try:
            response = requests.get(url, params=params)
            if response.status_code != 200:
                print(f"API Error: {response.status_code} - {response.text}")
                return None
                
            data = response.json()
            
            # Create DataFrame with all features
            prices_df = pd.DataFrame(data['prices'], columns=['timestamp', 'price'])
            volumes_df = pd.DataFrame(data['total_volumes'], columns=['timestamp', 'volume'])
            market_caps_df = pd.DataFrame(data['market_caps'], columns=['timestamp', 'market_cap'])
            
            # Merge all data
            df = prices_df.merge(volumes_df, on='timestamp').merge(market_caps_df, on='timestamp')
            df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = df[['date', 'price', 'volume', 'market_cap']].set_index('date')
            
            # Calculate 24h price change
            df['price_change_24h'] = df['price'].pct_change(periods=1) * 100
            df = df.dropna()  # Remove first row with NaN price change
            
            return df
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def get_current_price(self):
        """Fetch current price from CoinGecko API"""
        # Map common crypto symbols to their CoinGecko IDs
        symbol_to_id = {
            'BTC': 'bitcoin',
            'ETH': 'ethereum',
            'BNB': 'binancecoin',
            'XRP': 'ripple',
            'ADA': 'cardano',
            'SOL': 'solana',
            'DOT': 'polkadot',
            'DOGE': 'dogecoin',
            'AVAX': 'avalanche-2',
            'LINK': 'chainlink'
        }
        
        # Get the correct ID for the symbol
        crypto_id = symbol_to_id.get(self.crypto_symbol, self.crypto_symbol.lower())
        
        url = f"https://api.coingecko.com/api/v3/simple/price"
        params = {
            'ids': crypto_id,
            'vs_currencies': 'inr',
            'include_market_cap': 'true',
            'include_24hr_vol': 'true',
            'include_24hr_change': 'true'
        }
        
        try:
            response = requests.get(url, params=params)
            if response.status_code != 200:
                print(f"API Error: {response.status_code} - {response.text}")
                return None
                
            data = response.json()
            
            if crypto_id in data:
                return {
                    'price': data[crypto_id]['inr'],
                    'market_cap': data[crypto_id]['inr_market_cap'],
                    'volume': data[crypto_id]['inr_24h_vol'],
                    'change_24h': data[crypto_id]['inr_24h_change']
                }
            else:
                return None
        except Exception as e:
            print(f"Error fetching current price: {e}")
            return None
    
    def prepare_multistep_data(self, data, forecast_horizon=7):
        """Prepare data for multi-step prediction"""
        try:
            print("Preparing multi-step data...")
            
            # Check for NaN values
            if data.isna().any().any():
                print("Data contains NaN values, removing them")
                data = data.dropna()
            
            # Select features for training
            feature_columns = ['price', 'volume', 'market_cap', 'price_change_24h']
            feature_data = data[feature_columns].values
            
            print(f"Feature data shape: {feature_data.shape}")
            
            # Scale the data
            print("Scaling multi-feature data...")
            scaled_data = self.scaler.fit_transform(feature_data)
            
            print(f"Creating multi-step sequences of length {self.sequence_length}, predicting {forecast_horizon} steps")
            X, y = [], []
            
            # Create sequences that predict multiple future steps
            for i in range(self.sequence_length, len(scaled_data) - forecast_horizon + 1):
                # Input: previous sequence_length days
                X.append(scaled_data[i-self.sequence_length:i, :])
                # Output: next forecast_horizon price values
                y.append(scaled_data[i:i+forecast_horizon, 0])  # Only price column
            
            X, y = np.array(X), np.array(y)
            print(f"Created {len(X)} training examples with shape X: {X.shape}, y: {y.shape}")
            
            return X, y, scaled_data
            
        except Exception as e:
            print(f"Error in prepare_multistep_data: {e}")
            import traceback
            print(traceback.format_exc())
            return None, None, None
    
    def train_model(self, prediction_mode='single_step'):
        """Train LSTM model - supports single_step or multi_step mode"""
        try:
            # Get historical data
            print(f"Fetching historical data for training {self.crypto_symbol} model...")
            data = self.get_historical_data()
            if data is None:
                print("Failed to get historical data for training")
                return False
            
            print(f"Got {len(data)} data points for training")
            
            # Check for sufficient data
            min_data_needed = self.sequence_length + (30 if prediction_mode == 'multi_step' else 10)
            if len(data) < min_data_needed:
                print(f"Not enough data for training. Got {len(data)} points, need at least {min_data_needed}")
                return False
            
            # Prepare data based on mode
            if prediction_mode == 'multi_step':
                X, y, scaled_data = self.prepare_multistep_data(data, forecast_horizon=7)  # 7-day chunks
            else:
                X, y, scaled_data = self.prepare_data(data)  # Your existing single-step preparation
            
            if X is None:
                return False
            
            print(f"X shape: {X.shape}, y shape: {y.shape}")
            
            # Split into train and test sets
            train_size = int(len(X) * 0.8)
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Build LSTM model based on mode
            print(f"Building LSTM model for {prediction_mode} prediction...")
            try:
                model = Sequential()
                model.add(LSTM(units=64, return_sequences=True, input_shape=(self.sequence_length, self.n_features)))
                model.add(Dropout(0.3))
                model.add(LSTM(units=32, return_sequences=True))
                model.add(Dropout(0.3))
                model.add(LSTM(units=16, return_sequences=False))
                model.add(Dropout(0.2))
                model.add(Dense(units=16, activation='relu'))
                
                # Different output layer based on mode
                if prediction_mode == 'multi_step':
                    model.add(Dense(units=7))  # Predict 7 days at once
                else:
                    model.add(Dense(units=1))  # Predict 1 day
                
                # Add early stopping
                from tensorflow.keras.callbacks import EarlyStopping
                early_stopping = EarlyStopping(
                    monitor='val_loss',
                    patience=15,
                    restore_best_weights=True,
                    verbose=1
                )
                
                # Compile model
                model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
            except Exception as e:
                print(f"Error building model: {e}")
                import traceback
                print(traceback.format_exc())
                return False
            
            # Train model
            print("Training LSTM model...")
            try:
                history = model.fit(
                    X_train, y_train, 
                    batch_size=32, 
                    epochs=150,  # Increased epochs
                    validation_data=(X_test, y_test), 
                    callbacks=[early_stopping],  # Add early stopping
                    verbose=1,
                    shuffle=False
                )
            except Exception as e:
                print(f"Error training model: {e}")
                import traceback
                print(traceback.format_exc())
                return False
            
            # Save model and scaler
            print("Saving model and scaler...")
            try:
                os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
                model.save(self.model_path)
                joblib.dump(self.scaler, self.scaler_path)
                
                # Save prediction mode for later use
                import json
                mode_path = f'models/{self.crypto_symbol.lower()}_mode.json'
                with open(mode_path, 'w') as f:
                    json.dump({'prediction_mode': prediction_mode}, f)
                    
            except Exception as e:
                print(f"Error saving model: {e}")
                import traceback
                print(traceback.format_exc())
                return False
            
            self.model = model
            self.prediction_mode = prediction_mode
            print("Model training completed successfully")
            return True
            
        except Exception as e:
            print(f"Unexpected error in train_model: {e}")
            import traceback
            print(traceback.format_exc())
            return False
    
    def predict_future(self, days_ahead=30, chunk_size=7):
        """Predict future prices using chunked approach to reduce error accumulation"""
        try:
            # Check if model exists
            if self.model is None:
                print("Model doesn't exist, attempting to train with multi-step mode...")
                success = self.train_model(prediction_mode='multi_step')  # Use multi-step for better long-term predictions
                if not success:
                    print("Failed to train model")
                    return None, "Failed to train model"
            
            # Load prediction mode
            try:
                import json
                mode_path = f'models/{self.crypto_symbol.lower()}_mode.json'
                with open(mode_path, 'r') as f:
                    mode_data = json.load(f)
                    prediction_mode = mode_data.get('prediction_mode', 'single_step')
            except:
                prediction_mode = 'single_step'  # Fallback for existing models
            
            # Get recent data
            print(f"Fetching historical data for {self.crypto_symbol}...")
            data = self.get_historical_data()
            if data is None:
                print("Failed to get historical data")
                return None, "Failed to get historical data"
            
            print(f"Got data with shape {data.shape}")
            
            # Check for NaN values
            if data.isna().any().any():
                print("Data contains NaN values")
                data = data.dropna()
                if len(data) == 0:
                    return None, "Data contains only NaN values"
            
            # Check data size
            if len(data) < self.sequence_length:
                error_msg = f"Not enough data points. Got {len(data)} but need at least {self.sequence_length}."
                print(error_msg)
                return None, error_msg
            
            # Scale data
            try:
                print("Scaling multi-feature data...")
                feature_columns = ['price', 'volume', 'market_cap', 'price_change_24h']
                feature_data = data[feature_columns].values
                scaled_data = self.scaler.transform(feature_data)
            except Exception as e:
                print(f"Error during scaling: {e}")
                try:
                    print("Trying to fit and transform data...")
                    scaled_data = self.scaler.fit_transform(feature_data)
                except Exception as e2:
                    error_msg = f"Failed to scale data: {str(e2)}"
                    print(error_msg)
                    return None, error_msg
            
            # Get the last sequence for prediction
            print(f"Preparing last sequence data of length {self.sequence_length}...")
            last_sequence = scaled_data[-self.sequence_length:].reshape(1, self.sequence_length, self.n_features)
            
            # Initialize arrays for predictions
            future_dates = [data.index[-1] + timedelta(days=i+1) for i in range(days_ahead)]
            predictions = []
            
            # CHUNKED PREDICTION - Key improvement!
            print(f"Making chunked predictions (chunk_size={chunk_size})...")
            current_sequence = last_sequence.copy()
            
            for chunk_start in range(0, days_ahead, chunk_size):
                chunk_end = min(chunk_start + chunk_size, days_ahead)
                chunk_days = chunk_end - chunk_start
                
                try:
                    if prediction_mode == 'multi_step':
                        # Multi-step model predicts multiple days at once
                        chunk_pred = self.model.predict(current_sequence, verbose=0)[0]
                        predictions.extend(chunk_pred[:chunk_days])
                    else:
                        # Single-step model - predict each day in chunk
                        temp_sequence = current_sequence.copy()
                        for day in range(chunk_days):
                            pred_price = self.model.predict(temp_sequence, verbose=0)[0][0]
                            predictions.append(pred_price)
                            
                            # Update temp sequence for next day in chunk
                            if day < chunk_days - 1:  # Don't update on last day of chunk
                                last_features = temp_sequence[0, -1, :].copy()
                                last_features[0] = pred_price
                                price_change_ratio = pred_price / (temp_sequence[0, -1, 0] + 1e-8)
                                last_features[1] = last_features[1] * (0.8 + 0.4 * price_change_ratio)
                                last_features[2] = last_features[2] * price_change_ratio
                                
                                new_sequence = np.append(temp_sequence[:, 1:, :], 
                                                    last_features.reshape(1, 1, self.n_features), axis=1)
                                temp_sequence = new_sequence
                    
                    # Update main sequence only once per chunk (reduces error accumulation)
                    if chunk_end < days_ahead:
                        # Use the last predicted price from this chunk to update sequence
                        last_chunk_price = predictions[-1]
                        
                        # Update sequence with chunk's final prediction
                        for update_step in range(min(chunk_days, self.sequence_length)):
                            last_features = current_sequence[0, -1, :].copy()
                            if update_step == 0:
                                last_features[0] = last_chunk_price
                            else:
                                # Use recent predictions for multiple updates
                                last_features[0] = predictions[-(chunk_days-update_step)]
                            
                            price_change_ratio = last_features[0] / (current_sequence[0, -1, 0] + 1e-8)
                            last_features[1] = last_features[1] * (0.8 + 0.4 * price_change_ratio)
                            last_features[2] = last_features[2] * price_change_ratio
                            
                            new_sequence = np.append(current_sequence[:, 1:, :], 
                                                last_features.reshape(1, 1, self.n_features), axis=1)
                            current_sequence = new_sequence
                            
                except Exception as e:
                    error_msg = f"Error predicting chunk {chunk_start}-{chunk_end}: {str(e)}"
                    print(error_msg)
                    import traceback
                    print(traceback.format_exc())
                    return None, error_msg
            
            # Inverse transform predictions
            try:
                print("Inverse transforming predictions...")
                dummy_features = np.zeros((len(predictions), self.n_features))
                dummy_features[:, 0] = predictions
                
                inverse_transformed = self.scaler.inverse_transform(dummy_features)
                future_prices = inverse_transformed[:, 0]
            except Exception as e:
                error_msg = f"Error inverse transforming predictions: {str(e)}"
                print(error_msg)
                return None, error_msg
            
            # Create DataFrame with predictions
            future_df = pd.DataFrame({
                'date': future_dates,
                'predicted_price': future_prices
            })
            
            # Create plot
            print("Creating plot...")
            try:
                plt.figure(figsize=(12, 6))
                hist_data = data.reset_index()
                plt.plot(hist_data['date'], hist_data['price'], label='Historical Price', color='blue')
                plt.plot(future_df['date'], future_df['predicted_price'], 
                        label='Predicted Price (Chunked)', linestyle='--', color='red')
                plt.title(f'{self.crypto_symbol} Price Prediction (Chunked Multi-Step Model)')
                plt.xlabel('Date')
                plt.ylabel('Price (INR)')
                plt.grid(True)
                plt.legend()
                
                # Save plot to base64 string
                buf = io.BytesIO()
                plt.tight_layout()
                plt.savefig(buf, format='png')
                buf.seek(0)
                plot_data = base64.b64encode(buf.getvalue()).decode('utf-8')
                plt.close()
                
                return future_df, plot_data
                
            except Exception as e:
                error_msg = f"Error creating plot: {str(e)}"
                print(error_msg)
                import traceback
                print(traceback.format_exc())
                return None, error_msg
                
        except Exception as e:
            error_msg = f"Unexpected error in predict_future: {str(e)}"
            print(error_msg)
            import traceback
            print(traceback.format_exc())
            return None, error_msg

    
    def predict_specific_date(self, target_date):
        """Predict price for a specific date"""
        try:
            target_date = datetime.strptime(target_date, '%Y-%m-%d')
            days_ahead = (target_date - datetime.now()).days
            
            if days_ahead <= 0:
                return None, "Target date must be in the future"
            
            print(f"Attempting to predict {days_ahead} days ahead for {self.crypto_symbol}")
            
            # Get predictions for the required number of days ahead
            try:
                future_df, plot_data = self.predict_future(days_ahead=days_ahead)
                if future_df is None:
                    return None, "Prediction failed in predict_future method"
                
                # Get the prediction for the specific date
                prediction = future_df.iloc[-1]['predicted_price']
                
                return prediction, plot_data
            except Exception as e:
                import traceback
                print(f"Error in predict_future: {e}")
                print(traceback.format_exc())
                return None, f"Error during prediction: {str(e)}"
                
        except Exception as e:
            import traceback
            print(f"Error in predict_specific_date: {e}")
            print(traceback.format_exc())
            return None, str(e)    
        

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Custom Jinja filter for formatting
@app.template_filter('format_number')
def format_number(value):
    try:
        # Check if the value has a decimal part
        if isinstance(value, (float, str)) and '.' in str(value):
            # Split into integer and decimal parts
            parts = str(value).split('.')
            integer_part = int(parts[0])
            decimal_part = parts[1]
            
            # Format the integer part with Indian numbering system
            formatted_integer = format_number(integer_part)
            
            # Combine with the decimal part
            return f"{formatted_integer}.{decimal_part}"
        
        # Convert to integer for whole numbers
        num = int(value)
        
        # Handle negative numbers
        is_negative = num < 0
        num = abs(num)
        
        # Convert to string
        str_num = str(num)
        
        # Apply Indian number system formatting
        result = ""
        
        # Handle numbers with different lengths
        length = len(str_num)
        
        if length <= 3:
            # No commas needed for numbers up to 999
            result = str_num
        else:
            # Add commas according to Indian system (3-2-2-2...)
            # First get the rightmost 3 digits
            result = str_num[-3:]
            
            # Then add the rest in groups of 2 from the right
            for i in range(length - 3, 0, -2):
                if i >= 2:
                    result = str_num[i-2:i] + "," + result
                else:
                    result = str_num[0:i] + "," + result
        
        # Add negative sign if needed
        if is_negative:
            result = "-" + result
            
        return result
    except (ValueError, TypeError):
        return value


@app.template_filter('datetimeformat')
def datetimeformat(value, format='%d %B %Y'):
    if not value:
        return ''
    try:
        if isinstance(value, str):
            value = datetime.strptime(value, '%Y-%m-%d')  # or your stored format
        return value.strftime(format)
    except Exception:
        return value  # fallback if parsing fails


# Routes
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        role = request.form.get('role', 'user')
        
        # Check if username or email already exists
        if User.query.filter_by(username=username).first() or User.query.filter_by(email=email).first():
            flash('Username or email already exists!')
            return redirect(url_for('register'))
        
        # Create new user
        new_user = User(
            username=username,
            email=email,
            password_hash=generate_password_hash(password),
            role=role
        )
        
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password')
            
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/dashboard')
@login_required
def dashboard():
    if current_user.role == 'admin':
        # Show the most recent crypto predictions (change limit if you want)
        recent_predictions = (
            Prediction.query
            .filter_by(prediction_type='crypto')
            .order_by(Prediction.timestamp.desc())
            .limit(20)
            .all()
        )
        return render_template('dashboard.html', recent_predictions=recent_predictions)
    elif current_user.role == 'energy':
        # Energy provider dashboard with aggregate data
        energy_predictions = Prediction.query.filter_by(prediction_type='energy').all()
        
        total_users = len(set(p.user_id for p in energy_predictions))
        total_consumption = sum(
            safe_parse(p.result).get('monthly_consumption', 0) 
            for p in energy_predictions
        )
        avg_consumption = total_consumption / len(energy_predictions) if energy_predictions else 0
        
        dashboard_data = {
            'total_users': total_users,
            'total_predicted_consumption': round(total_consumption, 2),
            'avg_consumption_per_user': round(avg_consumption, 2),
            'recent_predictions': energy_predictions[-10:]
        }
        
        return render_template('dashboard.html', energy_data=dashboard_data)
    return render_template('dashboard.html')


# Crypto prediction routes
@app.route('/predict_crypto', methods=['GET', 'POST'])
@login_required
def predict_crypto():
    if request.method == 'POST':
        try:
            crypto_symbol = request.form.get('crypto_symbol', 'BTC').upper()
            prediction_type = request.form.get('prediction_type')

            print(f"Processing prediction request for {crypto_symbol}, type: {prediction_type}")

            # Initialize model
            crypto_model = CryptoModel(crypto_symbol=crypto_symbol)

            # Get current market data
            current_data = crypto_model.get_current_price()
            if current_data is None:
                flash(f"Could not fetch data for {crypto_symbol}. Please check the symbol and try again.")
                return redirect(url_for('predict_crypto'))

            result = {
                'crypto_symbol': crypto_symbol,
                'current_price': current_data['price'],
                'market_cap': current_data['market_cap'],
                'volume_24h': current_data['volume'],
                'change_24h': current_data['change_24h']
            }

            # Handle prediction type
            if prediction_type == 'specific_date':
                target_date_str = request.form.get('target_date')
                target_date = datetime.strptime(target_date_str, "%Y-%m-%d")
                today = datetime.now()
                days_ahead = (target_date - today).days

                if days_ahead <= 0:
                    flash("Target date must be in the future.")
                    return redirect(url_for('predict_crypto'))

                print(f"Predicting price for {crypto_symbol} on {target_date_str} ({days_ahead} days ahead)")

                # Predict all days until target date
                future_df, plot_data = crypto_model.predict_future(days_ahead=days_ahead)
                if future_df is None:
                    flash("Prediction failed.")
                    return redirect(url_for('predict_crypto'))

                future_df['date'] = pd.to_datetime(future_df['date']).dt.strftime('%Y-%m-%d')
                predictions = future_df.to_dict('records')
                for r in predictions:
                    r['predicted_price'] = float(r['predicted_price'])

                # Set result
                result['prediction_type'] = 'specific_date'
                result['target_date'] = target_date_str
                result['predictions'] = predictions
                result['main_price'] = predictions[-1]['predicted_price']
                result['plot_data'] = plot_data

            elif prediction_type == 'next_days':
                days_ahead = int(request.form.get('days_ahead', 30))
                target_date_str = (datetime.now() + timedelta(days=days_ahead)).strftime('%Y-%m-%d')

                print(f"Predicting {crypto_symbol} prices for next {days_ahead} days")

                future_df, plot_data = crypto_model.predict_future(days_ahead=days_ahead)
                if future_df is None:
                    flash("Prediction failed.")
                    return redirect(url_for('predict_crypto'))

                future_df['date'] = pd.to_datetime(future_df['date']).dt.strftime('%Y-%m-%d')
                predictions = future_df.to_dict('records')
                for r in predictions:
                    r['predicted_price'] = float(r['predicted_price'])

                # Set result
                result['prediction_type'] = 'next_days'
                result['days_ahead'] = days_ahead
                result['target_date'] = target_date_str
                result['predictions'] = predictions
                result['main_price'] = predictions[-1]['predicted_price']
                result['plot_data'] = plot_data

            # ----- Store in DB as ONE ROW -----
            result_to_save = dict(result)
            result_to_save.pop('plot_data', None)  # Remove base64 image before saving

            input_data = {
                'crypto_symbol': crypto_symbol,
                'prediction_type': prediction_type,
                'days_ahead': request.form.get('days_ahead', ''),
                'target_date': result.get('target_date', '')
            }

            new_prediction = Prediction(
                user_id=current_user.id,
                prediction_type='crypto',
                input_data=json.dumps(clean_for_json(input_data)),
                result=json.dumps(clean_for_json(result_to_save))
            )
            db.session.add(new_prediction)
            db.session.commit()

            # Render results
            return render_template('prediction/crypto_result.html', result=result)

        except Exception as e:
            print(f"Unexpected error in predict_crypto route: {e}")
            import traceback
            print(traceback.format_exc())
            flash(f"An unexpected error occurred: {str(e)}")
            return redirect(url_for('predict_crypto'))

    # GET request — show form
    crypto_list = [
        {'symbol': 'BTC', 'name': 'Bitcoin'},
        {'symbol': 'ETH', 'name': 'Ethereum'},
        {'symbol': 'BNB', 'name': 'Binance Coin'},
        {'symbol': 'XRP', 'name': 'Ripple'},
        {'symbol': 'ADA', 'name': 'Cardano'},
        {'symbol': 'SOL', 'name': 'Solana'},
        {'symbol': 'DOT', 'name': 'Polkadot'},
        {'symbol': 'DOGE', 'name': 'Dogecoin'},
        {'symbol': 'AVAX', 'name': 'Avalanche'},
        {'symbol': 'LINK', 'name': 'Chainlink'}
    ]

    min_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
    return render_template('prediction/crypto.html', crypto_list=crypto_list, min_date=min_date)


# Prediction routes
@app.route('/predict/loan', methods=['GET', 'POST'])
@login_required
def predict_loan():
    from models.loan_model import LoanDefaultPredictor 

    if request.method == 'POST':
        form_data = request.form.to_dict()

        # Convert string values to appropriate data types
        for key in form_data:
            try:
                if '.' in form_data[key]:
                    form_data[key] = float(form_data[key])
                else:
                    form_data[key] = int(form_data[key])
            except:
                pass  # Leave as string if conversion fails

        # Predict
        predictor = LoanDefaultPredictor()
        result = predictor.predict(form_data)

        # Save prediction to database
        input_str = str(form_data)
        result_str = str(result)
        prediction = Prediction(
            user_id=current_user.id,
            prediction_type='loan',
            input_data=input_str,
            result=result_str
        )
        db.session.add(prediction)
        db.session.commit()

        return render_template('prediction/loan_result.html', result=result, now=datetime.now())

    return render_template('prediction/loan.html')

from models.energy_model import EnergyConsumptionPredictor
@app.route('/predict/energy', methods=['GET', 'POST'])
@login_required
def predict_energy():
    if request.method == 'POST':
        form_data = request.form.to_dict()
        predictor = EnergyConsumptionPredictor()
        prediction_result = predictor.predict(form_data)
        if not prediction_result.get('error'):
            # Create a clean version without plot data and error field for storage
            result_to_save = dict(prediction_result)
            result_to_save.pop('daily_prediction_chart', None)
            result_to_save.pop('consumption_breakdown', None)
            
            # Ensure error field is completely removed
            if 'error' in result_to_save:
                del result_to_save['error']
            
            new_prediction = Prediction(
                user_id=current_user.id,
                prediction_type='energy',
                input_data=json.dumps(clean_for_json(form_data)),
                result=json.dumps(clean_for_json(result_to_save))
            )
            db.session.add(new_prediction)
            db.session.commit()
        
        return render_template('prediction/energy_result.html', result=prediction_result)
    return render_template('prediction/energy.html')

@app.route('/predict/air_quality', methods=['GET', 'POST'])
@login_required
def predict_air_quality():
    if request.method == 'POST':
        try:
            city = request.form.get('city')
            api_key = "cb49b000013b5a70ae3d43163401dacc" #Use your API key, this is invalidated 

            # First call the Geocoding API
            geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={city}&limit=1&appid={api_key}"
            geo_response = requests.get(geo_url)
            geo_data = geo_response.json()

            if not geo_data:
                flash(f"City '{city}' not found. Please try another city.")
                return redirect(url_for('predict_air_quality'))

            lat = geo_data[0]['lat']
            lon = geo_data[0]['lon']

            # Now call the Air Pollution API
            air_url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={api_key}"
            air_response = requests.get(air_url)
            air_data = air_response.json()

            if "list" not in air_data or len(air_data["list"]) == 0:
                flash("No air quality data available for this location.")
                return redirect(url_for('predict_air_quality'))

            current_time = datetime.now().strftime('%B %d, %Y, %I:%M %p')
            air_quality = air_data["list"][0]
            timestamp = datetime.now()
            
            # Helper functions for processing
            def get_aqi_status(aqi):
                statuses = {1: "Good", 2: "Fair", 3: "Moderate", 4: "Poor", 5: "Very Poor"}
                return statuses.get(aqi, "Unknown")

            def get_health_advice(aqi):
                if aqi == 1:
                    return "Air quality is satisfactory. Perfect for outdoor activities."
                elif aqi == 2:
                    return "Air quality is acceptable. Generally safe for most people."
                elif aqi == 3:
                    return "Sensitive groups may experience minor breathing discomfort."
                elif aqi == 4:
                    return "Everyone may experience breathing difficulties. Limit outdoor activities."
                else:
                    return "Health alert! Avoid outdoor activities. Stay indoors."

            aqi_value = air_quality["main"]["aqi"]
            components = air_quality["components"]

            # Create result for display
            result = {
                "city": city,
                "latitude": lat,
                "longitude": lon,
                "aqi": aqi_value,
                "components": components
            }

            # Store comprehensive data in database - ENHANCED VERSION
            input_data = {
                'city': city,
                'latitude': lat,
                'longitude': lon,
                'query_time': timestamp.isoformat()
            }

            # FIXED: Store all processed data needed for reports
            result_to_save = {
                'city': city,
                'latitude': lat,
                'longitude': lon,
                'aqi': aqi_value,
                'components': components,
                'timestamp': timestamp.isoformat(),
                'current_time': current_time,
                # Add processed fields for detailed view
                'date': timestamp.strftime("%Y-%m-%d"),
                'time': timestamp.strftime("%H:%M"),
                'status': get_aqi_status(aqi_value),
                'health_advice': get_health_advice(aqi_value),
                # Store individual component values for easy access
                'co': components.get('co'),
                'no2': components.get('no2'),
                'pm2_5': components.get('pm2_5'),
                'pm10': components.get('pm10'),
                'so2': components.get('so2'),
                'o3': components.get('o3')
            }

            # Save to database
            new_prediction = Prediction(
                user_id=current_user.id,
                prediction_type='air_quality',
                input_data=json.dumps(clean_for_json(input_data)),
                result=json.dumps(clean_for_json(result_to_save))
            )

            db.session.add(new_prediction)
            db.session.commit()

            print(f"Successfully saved air quality prediction for {city}")  # Debug log

            return render_template('prediction/air_quality_result.html', result=result, current_time=current_time)

        except Exception as e:
            print(f"Unexpected error in predict_air_quality: {e}")
            import traceback
            print(traceback.format_exc())
            flash("An unexpected error occurred.")
            return redirect(url_for('predict_air_quality'))

    return render_template('prediction/air_quality.html')


def get_air_quality_forecast(lat, lon, api_key):
    url = f"https://api.openweathermap.org/data/2.5/air_pollution/forecast"
    params = {"lat": lat, "lon": lon, "appid": api_key}
    response = requests.get(url, params=params)
    data = response.json()

    # Reduce to one forecast per day (e.g., 12:00 PM)
    from datetime import datetime

    daily_forecast = {}
    for item in data.get("list", []):
        dt = datetime.utcfromtimestamp(item["dt"])
        if dt.hour == 12:
            date_str = dt.date().isoformat()
            if date_str not in daily_forecast:
                daily_forecast[date_str] = {
                    "date": date_str,
                    "aqi": item["main"]["aqi"],
                    "components": item["components"]
                }

    return list(daily_forecast.values())  # Return as list for template

@app.route('/reports')
@login_required
def reports():
    user_role = current_user.role
    if user_role == 'environmental':
        return redirect(url_for('environmental_reports'))
    elif user_role == 'financial':
        return redirect(url_for('financial_reports'))
    elif user_role == 'energy':
        return redirect(url_for('energy_provider_reports'))
    elif user_role in ['user', 'admin']:  
        return render_template('reports/customer_reports.html')
    else:
        flash("No reports available for this role.")
        return redirect(url_for('dashboard'))

@app.route('/reports/loan')
@login_required
def loan_reports():
    loan_preds = Prediction.query.filter_by(
        user_id=current_user.id,
        prediction_type='loan'
    ).order_by(Prediction.timestamp.desc()).all()

    total = len(loan_preds)
    high, low = 0, 0
    probs = []
    
    # NEW: Risk score distribution bins
    risk_score_bins = {
        '0-20%': 0,
        '21-40%': 0, 
        '41-60%': 0,
        '61-80%': 0,
        '81-100%': 0
    }
    
    recent_predictions = []

    for pred in loan_preds:
        try:
            res = eval(pred.result) if isinstance(pred.result, str) else pred.result
            prob = float(res['default_probability'])
            risk = res.get('risk_level', 'Unknown')
            timestamp = pred.timestamp.strftime("%d-%B-%Y")

            # Extract and format loan amount
            try:
                input_data = ast.literal_eval(pred.input_data) if isinstance(pred.input_data, str) else pred.input_data
                raw_amount = input_data.get("loan_amount", 0)
                formatted_amount = f"₹{format_number(raw_amount)}" if isinstance(raw_amount, (int, float)) else "-"
            except Exception as e:
                print(f"Error parsing input_data: {e}")
                formatted_amount = "-"

            # Risk type counts
            if risk in ["High Risk", "Very High Risk"]:
                high += 1
            elif risk == "Low Risk":
                low += 1

            # NEW: Bin the risk scores for distribution chart
            risk_percentage = prob * 100
            if risk_percentage <= 20:
                risk_score_bins['0-20%'] += 1
            elif risk_percentage <= 40:
                risk_score_bins['21-40%'] += 1
            elif risk_percentage <= 60:
                risk_score_bins['41-60%'] += 1
            elif risk_percentage <= 80:
                risk_score_bins['61-80%'] += 1
            else:
                risk_score_bins['81-100%'] += 1

            # Aggregate for average
            probs.append(prob * 100)

            # Append to recent predictions
            recent_predictions.append({
                'date': timestamp,
                'riskLevel': risk.replace(' Risk', ''),
                'probability': f"{prob * 100:.0f}%",
                'loanAmount': formatted_amount,
                'status': 'Approved' if prob < 0.5 else 'Rejected'
            })

        except Exception as e:
            print(f"Error parsing prediction result: {e}")
            continue

    avg_risk_score = round(sum(probs) / len(probs), 2) if probs else 0

    risk_dist = {
        'low': low,
        'medium': total - low - high,
        'high': high
    }

    # FIXED: Create report_data object with new risk score distribution
    report_data = {
        'total_predictions': total,
        'high_risk_loans': high,
        'low_risk_loans': low,
        'avg_risk_score': avg_risk_score,
        'risk_distribution': risk_dist,
        'risk_score_distribution': risk_score_bins,  # NEW: For the new chart
        'recent_predictions': recent_predictions
    }

    return render_template('reports/loan_report.html', report_data=report_data)


def safe_parse_prediction_data(data_string):
    """Safely parse prediction data with multiple fallback methods"""
    if not data_string:
        return {}
    
    if isinstance(data_string, dict):
        return data_string
    
    if not isinstance(data_string, str):
        return {}
    
    # Method 1: Try JSON parsing
    try:
        import json
        return json.loads(data_string)
    except json.JSONDecodeError:
        pass
    
    # Method 2: Try ast.literal_eval
    try:
        return ast.literal_eval(data_string)
    except (ValueError, SyntaxError):
        pass
    
    # Method 3: Try to extract key-value pairs using regex
    try:
        import re
        # Look for patterns like 'key': 'value' or "key": "value"
        pattern = r"['\"]([^'\"]+)['\"]:\s*['\"]([^'\"]+)['\"]"
        matches = re.findall(pattern, data_string)
        if matches:
            return {key: value for key, value in matches}
    except:
        pass
    
    # Method 4: Try to extract numeric values
    try:
        import re
        # Look for crypto_symbol, current_price, predicted_price patterns
        result = {}
        
        # Extract crypto symbol
        crypto_match = re.search(r"crypto_symbol['\"]?\s*:\s*['\"]?([A-Z]+)['\"]?", data_string)
        if crypto_match:
            result['crypto_symbol'] = crypto_match.group(1)
        
        # Extract current price
        current_price_match = re.search(r"current_price['\"]?\s*:\s*([0-9.]+)", data_string)
        if current_price_match:
            result['current_price'] = float(current_price_match.group(1))
        
        # Extract predicted price
        predicted_price_match = re.search(r"predicted_price['\"]?\s*:\s*([0-9.]+)", data_string)
        if predicted_price_match:
            result['predicted_price'] = float(predicted_price_match.group(1))
        
        if result:
            return result
    except:
        pass
    
    print(f"Warning: Could not parse data: {data_string[:100]}...")
    return {}

# Reports for crypto
@app.route('/reports/crypto')
@login_required
def crypto_reports():
    from collections import defaultdict
    from datetime import datetime, timedelta, date
    import requests
    import time  # you had this, leaving it in case you log timings

    print("\n=== Generating Crypto Report (last 30 days continuous actuals) ===")

    # ---------- helpers ----------
    def to_float(v):
        try:
            if isinstance(v, str):
                v = v.replace('₹', '').replace(',', '').strip()
            return float(v)
        except Exception:
            return None

    def get_symbol_id_map():
        return {
            'BTC': 'bitcoin',
            'ETH': 'ethereum',
            'BNB': 'binancecoin',
            'XRP': 'ripple',
            'ADA': 'cardano',
            'SOL': 'solana',
            'DOT': 'polkadot',
            'DOGE': 'dogecoin',
            'AVAX': 'avalanche-2',
            'LINK': 'chainlink'
        }

    def fetch_historical_prices(symbol, start_dt, end_dt):
        """
        Fetch INR prices between start_dt and end_dt (inclusive) from CoinGecko.
        Returns { 'YYYY-MM-DD': price_float }
        """
        symbol_to_id = get_symbol_id_map()
        crypto_id = symbol_to_id.get(symbol, symbol.lower())

        url = f"https://api.coingecko.com/api/v3/coins/{crypto_id}/market_chart/range"
        params = {
            "vs_currency": "inr",
            "from": int(datetime.combine(start_dt, datetime.min.time()).timestamp()),
            "to": int(datetime.combine(end_dt, datetime.max.time()).timestamp())
        }

        try:
            r = requests.get(url, params=params, timeout=20)
            r.raise_for_status()
            data = r.json()
            prices = data.get("prices", [])

            by_date = {}
            for ts_ms, price in prices:
                d = datetime.utcfromtimestamp(ts_ms / 1000.0).date().isoformat()
                by_date[d] = price  # keep the last price for that date
            return by_date
        except Exception as e:
            print(f"CoinGecko fetch failed for {symbol}: {e}")
            return {}

    # ---------- pull predictions ----------
    crypto_predictions = (Prediction.query
                          .filter_by(user_id=current_user.id, prediction_type='crypto')
                          .order_by(Prediction.timestamp.asc())  # asc for chronological chart
                          .all())

    total_predictions = len(crypto_predictions)
    crypto_count = defaultdict(int)
    total_change = 0.0
    correct_predictions = 0
    valid_predictions = 0
    recent_predictions = []

    # For continuous chart
    symbols_used = set()
    # Store predicted price only on the date the prediction was made
    predicted_by_symbol_and_date = defaultdict(dict)

    # --------- (kept from your version) provisional trend + metrics ---------
    # We'll still fill this, but the final chart will use the continuous 30-day series we build later.
    price_trends_by_symbol_provisional = defaultdict(lambda: {
        "labels": [],
        "predicted": [],
        "actual": []
    })

    # Keep your old per-symbol prediction dates (not used for the final chart, but kept if needed)
    per_symbol_dates = defaultdict(list)

    for pred in crypto_predictions:
        input_data = safe_parse(pred.input_data)
        result_data = safe_parse(pred.result)

        symbol = (
            result_data.get("crypto_symbol")
            or input_data.get("crypto_symbol")
            or "N/A"
        )
        prediction_type = (
            result_data.get("prediction_type")
            or input_data.get("prediction_type")
            or "N/A"
        )
        target_date = (
            result_data.get("target_date")
            or input_data.get("target_date")
            or ""
        )

        symbols_used.add(symbol)

        current_price = to_float(result_data.get("current_price"))
        predicted_price = to_float(result_data.get("predicted_price"))

        # handle multi-day prediction: take the last predicted point
        if predicted_price is None and isinstance(result_data.get("predictions"), list):
            preds_list = result_data["predictions"]
            if preds_list:
                predicted_price = to_float(preds_list[-1].get("predicted_price"))

        # table display date
        disp_date = (
            pred.timestamp.strftime("%Y-%m-%d")
            if not isinstance(pred.timestamp, str)
            else pred.timestamp.split(" ")[0]
        )

        # store predicted for overlay on continuous chart (prediction date only)
        if predicted_price is not None:
            predicted_by_symbol_and_date[symbol][disp_date] = predicted_price

        # collect dates for CG fetch (old logic, retained)
        try:
            per_symbol_dates[symbol].append(datetime.strptime(disp_date, "%Y-%m-%d").date())
        except Exception:
            pass

        # metrics
        if current_price is not None and predicted_price is not None:
            change_percent = ((predicted_price - current_price) / current_price) * 100
            change_str = f"{change_percent:+.2f}%"
            total_change += abs(change_percent)
            valid_predictions += 1

            # naive correctness (<5% err)
            if abs(predicted_price - current_price) / current_price < 0.05:
                correct_predictions += 1
        else:
            change_str = "N/A"

        # status
        if prediction_type == "specific_date" and target_date:
            today = datetime.today().strftime("%Y-%m-%d")
            status = "Active" if target_date >= today else "Completed"
        else:
            status = "Completed"

        recent_predictions.append({
            "id": pred.id,
            "date": disp_date,
            "target_date": target_date,
            "crypto": symbol,
            "type": "Next Days" if prediction_type == "next_days" else "Specific Date",
            "current": f"₹{current_price:,.2f}" if current_price is not None else "N/A",
            "predicted": f"₹{predicted_price:,.2f}" if predicted_price is not None else "N/A",
            "change": change_str,
            "status": status
        })

        crypto_count[symbol] += 1

        # Fill provisional trend (kept intact)
        if current_price is not None and predicted_price is not None:
            pt = price_trends_by_symbol_provisional[symbol]
            pt["labels"].append(disp_date)
            pt["predicted"].append(predicted_price)
            pt["actual"].append(current_price)

    # newest first in table
    recent_predictions = sorted(recent_predictions, key=lambda x: x["date"], reverse=True)

    # ---------- Build continuous last-N-days trend (final data for the charts) ----------
    DAYS = 30
    end_d = get_ist_now().date()
    start_d = end_d - timedelta(days=DAYS - 1)
    all_dates = [(start_d + timedelta(days=i)).isoformat() for i in range(DAYS)]

    # If the user has no predictions yet, still show BTC so chart area isn't empty
    if not symbols_used:
        symbols_used.add('BTC')

    price_trends_by_symbol = {}

    for symbol in symbols_used:
        actual_by_date = fetch_historical_prices(symbol, start_d, end_d)

        predicted_series = []
        actual_series = []
        for ds in all_dates:
            actual_series.append(actual_by_date.get(ds, None))
            pred_val = predicted_by_symbol_and_date[symbol].get(ds)
            predicted_series.append(pred_val if pred_val is not None else None)

        price_trends_by_symbol[symbol] = {
            "labels": all_dates,
            "predicted": predicted_series,
            "actual": actual_series
        }

    # ---------- cards ----------
    accuracy_rate = (correct_predictions / valid_predictions) * 100 if valid_predictions else 0.0
    avg_price_change = (total_change / valid_predictions) if valid_predictions else 0.0
    most_predicted = (
        max(crypto_count.items(), key=lambda x: x[1])[0]
        if crypto_count else (next(iter(symbols_used), "N/A"))
    )

    # default symbol to show first
    default_symbol = most_predicted if most_predicted != "N/A" else (next(iter(price_trends_by_symbol.keys()), None))
    default_trend = price_trends_by_symbol.get(default_symbol, {"labels": [], "predicted": [], "actual": []})

    report_data = {
        "totalPredictions": total_predictions,
        "accuracyRate": round(accuracy_rate, 2),
        "avgPriceChange": round(avg_price_change, 2),
        "mostPredicted": most_predicted,
        "distribution": dict(crypto_count),
        "priceTrends": default_trend,                      # initial chart draw
        "allPriceTrends": dict(price_trends_by_symbol),    # to switch via dropdown
        "recentPredictions": recent_predictions
    }

    print("=== Crypto Report Completed ===\n")
    return render_template("reports/crypto_report.html", report_data=report_data)


@app.route('/prediction/crypto/<int:prediction_id>')
@login_required
def view_crypto_prediction(prediction_id):
    """Show a previously saved crypto prediction in the same crypto_result.html view,
    regenerating the plot from the saved data."""
    pred = Prediction.query.get_or_404(prediction_id)

    # Only owner or admin
    if pred.user_id != current_user.id and current_user.role != 'admin':
        flash("You don't have permission to view this prediction.", "danger")
        return redirect(url_for('dashboard'))

    # ---------- helpers ----------
    def to_float(v):
        try:
            if isinstance(v, str):
                v = v.replace('₹', '').replace(',', '').strip()
            return float(v)
        except Exception:
            return None

    def nz(v, default=0.0):
        """Return a number, else safe default."""
        f = to_float(v)
        return f if f is not None else default

    # Parse stored blobs
    input_data = safe_parse(pred.input_data)
    result_data = safe_parse(pred.result)

    prediction_type = result_data.get('prediction_type') or input_data.get('prediction_type')

    # Build the structure the template expects
    result = {
        'crypto_symbol': result_data.get('crypto_symbol') or input_data.get('crypto_symbol', 'N/A'),
        'current_price': nz(result_data.get('current_price')),
        'market_cap': nz(result_data.get('market_cap')),
        'volume_24h': nz(result_data.get('volume_24h') or result_data.get('volume')),
        'change_24h': nz(result_data.get('change_24h')),
        'prediction_type': prediction_type,
        'plot_data': None,
        'main_price': 0.0,  # Default value
        'predicted_price': 0.0  # Default value
    }

    # ---------- specific_date (FIXED) ----------
    if prediction_type == 'specific_date':
        result['target_date'] = result_data.get('target_date') or input_data.get('target_date')
        
        # Try multiple ways to get the predicted price (same as saving logic)
        predicted_price = nz(result_data.get('predicted_price'))
        
        # If no direct predicted_price, try main_price
        if predicted_price == 0:
            predicted_price = nz(result_data.get('main_price'))
        
        # If still no price, try to get from predictions array
        if predicted_price == 0 and result_data.get('predictions'):
            predictions_list = result_data.get('predictions', [])
            if predictions_list:
                # Get the last prediction (target date prediction)
                predicted_price = nz(predictions_list[-1].get('predicted_price'))
        
        result['predicted_price'] = predicted_price
        result['main_price'] = predicted_price
        
        # Set up predictions array for the template (MISSING PART)
        predictions_list = result_data.get('predictions', [])
        if predictions_list:
            clean_preds = []
            for p in predictions_list:
                clean_preds.append({
                    'date': str(p.get('date')),
                    'predicted_price': nz(p.get('predicted_price'))
                })
            result['predictions'] = clean_preds
        else:
            # Create single prediction entry for specific date
            result['predictions'] = [{
                'date': result['target_date'],
                'predicted_price': predicted_price
            }]
        
        result['plot_data'] = _make_specific_date_plot(
            symbol=result['crypto_symbol'],
            current_price=result['current_price'],
            target_date=result['target_date'],
            predicted_price=result['predicted_price'],
            predictions_list=result.get('predictions', [])
        )

    # ---------- next_days (keep as is) ----------
    elif prediction_type == 'next_days':
        preds = result_data.get('predictions', [])
        clean_preds = []
        last_predicted_price = 0.0
        
        for p in preds:
            pred_price = nz(p.get('predicted_price'))
            clean_preds.append({
                'date': str(p.get('date')),
                'predicted_price': pred_price
            })
            last_predicted_price = pred_price # Keep track of last price

        result['days_ahead'] = result_data.get('days_ahead') or input_data.get('days_ahead')
        result['predictions'] = clean_preds
        result['main_price'] = last_predicted_price # Set main_price to last prediction
        result['predicted_price'] = last_predicted_price
        
        result['plot_data'] = _make_next_days_plot(
            symbol=result['crypto_symbol'],
            current_price=result['current_price'],
            preds=clean_preds
        )

    # ---------- fallback for other cases ----------
    else:
        # Try to get main_price from result_data, fallback to predicted_price
        main_price = nz(result_data.get('main_price', result_data.get('predicted_price')))
        result['main_price'] = main_price
        result['predicted_price'] = main_price

    return render_template('prediction/crypto_result.html', result=result)


def _make_specific_date_plot(symbol, current_price, target_date, predicted_price, predictions_list=None):
    """Build a unified time series plot for 'specific_date' predictions."""
    try:
        import matplotlib.pyplot as plt
        import io, base64
        import pandas as pd
        from datetime import datetime, timedelta
        import matplotlib.dates as mdates
        import matplotlib.ticker as mticker

        # Custom formatter for Indian number system (using your existing logic)
        def indian_price_formatter(x, pos=None):
            """Format y-axis prices with Indian comma system"""
            if x == 0:
                return '0'
            
            # Convert to integer and format with Indian commas
            num = int(x)
            is_negative = num < 0
            num = abs(num)
            str_num = str(num)
            
            # Apply Indian number system formatting (3-2-2-2...)
            result = ""
            length = len(str_num)
            if length <= 3:
                result = str_num
            else:
                # First get the rightmost 3 digits
                result = str_num[-3:]
                # Then add the rest in groups of 2 from the right
                for i in range(length - 3, 0, -2):
                    if i >= 2:
                        result = str_num[i-2:i] + "," + result
                    else:
                        result = str_num[0:i] + "," + result
            
            if is_negative:
                result = "-" + result
            return "₹" + result

        # Ensure values are not None
        current_price = current_price if current_price is not None else 0
        predicted_price = predicted_price if predicted_price is not None else 0

        fig, ax = plt.subplots(figsize=(12, 5))

        # NEW: Use full predictions array if available
        if predictions_list and len(predictions_list) > 1:
            # Plot the actual day-by-day predictions
            df = pd.DataFrame(predictions_list)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            
            ax.plot(df['date'], df['predicted_price'],
                   label='Predicted Price', linestyle='--', marker='x', color='red')
        else:
            # Fallback to simple two-point plot
            current_date = datetime.now().date()
            target_date_obj = datetime.strptime(target_date, '%Y-%m-%d').date()
            pred_dates = [current_date, target_date_obj]
            pred_prices = [current_price, predicted_price]
            
            ax.plot(pred_dates, pred_prices,
                   label='Predicted Price', linestyle='--', marker='x', color='red')

        # Add horizontal reference line
        if current_price is not None and current_price > 0:
            ax.axhline(y=current_price, color='gray', linestyle=':',
                      alpha=0.7, label='Current Price Reference')

        # Format y-axis with Indian comma system
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(indian_price_formatter))
        
        # Format x-axis dates as "1 May 2025"
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(predictions_list or []) // 8)))

        ax.set_title(f'{symbol} Price Prediction for {target_date}')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price (INR)')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45)
        fig.autofmt_xdate()

        buf = io.BytesIO()
        plt.tight_layout()
        fig.savefig(buf, format='png')
        buf.seek(0)
        plot_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)

        return plot_b64

    except Exception as e:
        print(f"Plot error (specific_date): {e}")
        return None

def _make_next_days_plot(symbol, current_price, preds):
    """Build a unified time series plot for 'next_days' predictions."""
    try:
        import matplotlib.pyplot as plt
        import io, base64
        import pandas as pd
        import matplotlib.dates as mdates
        import matplotlib.ticker as mticker

        # Custom formatter for Indian number system (using your existing logic)
        def indian_price_formatter(x, pos=None):
            """Format y-axis prices with Indian comma system"""
            if x == 0:
                return '0'
            
            # Convert to integer and format with Indian commas
            num = int(x)
            is_negative = num < 0
            num = abs(num)
            str_num = str(num)
            
            # Apply Indian number system formatting (3-2-2-2...)
            result = ""
            length = len(str_num)
            if length <= 3:
                result = str_num
            else:
                # First get the rightmost 3 digits
                result = str_num[-3:]
                # Then add the rest in groups of 2 from the right
                for i in range(length - 3, 0, -2):
                    if i >= 2:
                        result = str_num[i-2:i] + "," + result
                    else:
                        result = str_num[0:i] + "," + result
            
            if is_negative:
                result = "-" + result
            return "₹" + result

        if not preds:
            return None

        df = pd.DataFrame(preds)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')

        fig, ax = plt.subplots(figsize=(12, 5))

        # Plot predicted prices
        ax.plot(df['date'], df['predicted_price'],
               label='Predicted Price', linestyle='--', marker='x', color='red')

        # Add horizontal line for current price reference if available
        if current_price is not None and current_price > 0:
            ax.axhline(y=current_price, color='gray', linestyle=':',
                      alpha=0.7, label='Current Price Reference')

        # Format y-axis with Indian comma system
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(indian_price_formatter))
        
        # Format x-axis dates as "1 May 2025"
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(df) // 8)))

        ax.set_title(f'{symbol} Price Prediction (Next {len(df)} days)')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price (INR)')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45)
        fig.autofmt_xdate()

        buf = io.BytesIO()
        plt.tight_layout()
        fig.savefig(buf, format='png')
        buf.seek(0)
        plot_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)

        return plot_b64

    except Exception as e:
        print(f"Plot error (next_days): {e}")
        return None


@app.route('/reports/energy')
@login_required
def energy_reports():
    energy_predictions = Prediction.query.filter_by(
        user_id=current_user.id,
        prediction_type='energy'
    ).order_by(Prediction.timestamp.desc()).all()
    
    total_predictions = len(energy_predictions)
    total_consumption = 0
    total_cost = 0
    total_carbon = 0
    building_type_dist = defaultdict(int)
    
    monthly_trends = defaultdict(float)  # Total aggregated
    monthly_trends_by_type = defaultdict(lambda: defaultdict(float))  # Per building type
    monthly_prediction_counts = defaultdict(int)  # Count predictions per month
    
    recent_predictions = []
    
    for pred in energy_predictions:
        try:
            result_data = safe_parse(pred.result)
            input_data = safe_parse(pred.input_data)
            
            consumption = result_data.get('monthly_consumption', 0)
            cost = result_data.get('monthly_cost', 0)
            carbon_footprint = result_data.get('carbon_footprint', 0)
            building_type = input_data.get('building_type', 'Unknown').lower()
            
            total_consumption += consumption
            total_cost += cost
            total_carbon += carbon_footprint
            building_type_dist[building_type] += 1
            
            # Monthly aggregation with building type separation
            month_key = pred.timestamp.strftime("%Y-%m")
            monthly_trends[month_key] += consumption
            monthly_trends_by_type[building_type][month_key] += consumption
            monthly_prediction_counts[month_key] += 1
            
            # Format for recent predictions table
            recent_predictions.append({
                'date': pred.timestamp.strftime("%Y-%m-%d"),
                'building_type': building_type.title(),
                'consumption': f"{consumption:.1f} kWh",
                'cost': f"₹{cost:.2f}",
                'carbon_footprint': f"{carbon_footprint:.2f} tons"
            })
            
        except Exception as e:
            continue
    
    avg_consumption = total_consumption / total_predictions if total_predictions > 0 else 0
    
    report_data = {
        'total_predictions': total_predictions,
        'avg_monthly_consumption': round(avg_consumption, 2),
        'total_projected_cost': round(total_cost, 2),
        'total_carbon_footprint': round(total_carbon, 2),
        'building_type_distribution': dict(building_type_dist),
        'monthly_trends': dict(monthly_trends),
        'monthly_trends_by_type': {k: dict(v) for k, v in monthly_trends_by_type.items()},  # NEW
        'monthly_prediction_counts': dict(monthly_prediction_counts),  # NEW
        'recent_predictions': recent_predictions[:10]
    }
    
    return render_template('reports/energy_report.html', report_data=report_data)

@app.route('/reports/energy-provider')
@login_required
def energy_provider_reports():
    if current_user.role != 'energy':
        flash('Access denied. Energy provider access required.', 'danger')
        return redirect(url_for('dashboard'))
    
    # Get all energy predictions from all users (energy providers see aggregate data)
    energy_predictions = Prediction.query.filter_by(
        prediction_type='energy'
    ).order_by(Prediction.timestamp.desc()).limit(100).all()
    
    # Initialize counters and data structures
    total_predictions = len(energy_predictions)
    total_consumption = 0
    total_cost = 0
    total_carbon = 0
    building_type_dist = defaultdict(int)
    monthly_trends = defaultdict(float)
    monthly_trends_by_type = defaultdict(lambda: defaultdict(float))
    user_consumption = defaultdict(float)
    recent_predictions = []
    
    # Process predictions for display
    for pred in energy_predictions:
        try:
            result_data = safe_parse(pred.result)
            input_data = safe_parse(pred.input_data)
            
            # Extract key metrics
            consumption = result_data.get('monthly_consumption', 0)
            cost = result_data.get('monthly_cost', 0)
            carbon_footprint = result_data.get('carbon_footprint', 0)
            building_type = input_data.get('building_type', 'Unknown').title()
            
            # Convert to float for calculations
            try:
                consumption = float(consumption) if consumption else 0
                cost = float(cost) if cost else 0
                carbon_footprint = float(carbon_footprint) if carbon_footprint else 0
            except (ValueError, TypeError):
                consumption = cost = carbon_footprint = 0
            
            # Aggregate totals
            total_consumption += consumption
            total_cost += cost
            total_carbon += carbon_footprint
            
            # Building type distribution
            building_type_dist[building_type] += 1
            
            # Monthly aggregation
            month_key = pred.timestamp.strftime("%Y-%m")
            monthly_trends[month_key] += consumption
            monthly_trends_by_type[building_type][month_key] += consumption
            
            # User consumption tracking
            user_consumption[pred.user.username] += consumption
            
            # Format for recent predictions table
            recent_predictions.append({
                'id': pred.id,
                'date': pred.timestamp.strftime("%Y-%m-%d"),
                'time': pred.timestamp.strftime("%H:%M"),
                'user': pred.user.username,
                'building_type': building_type,
                'consumption': f"{consumption:.1f} kWh",
                'cost': f"₹{cost:.2f}",
                'carbon_footprint': f"{carbon_footprint:.2f} tons",
                'efficiency_rating': 'High' if consumption < 300 else 'Medium' if consumption < 600 else 'Low'
            })
            
        except Exception as e:
            print(f"Error processing energy prediction {pred.id}: {e}")
            continue
    
    # Calculate averages and insights
    avg_consumption = total_consumption / total_predictions if total_predictions > 0 else 0
    avg_cost = total_cost / total_predictions if total_predictions > 0 else 0
    avg_carbon = total_carbon / total_predictions if total_predictions > 0 else 0
    
    # Top consumers (limit to top 10)
    top_consumers = sorted(user_consumption.items(), key=lambda x: x[1], reverse=True)[:10]
    
    # Peak consumption months
    peak_months = sorted(monthly_trends.items(), key=lambda x: x[1], reverse=True)[:5]
    
    # Efficiency insights
    high_efficiency = sum(1 for p in recent_predictions if p['efficiency_rating'] == 'High')
    medium_efficiency = sum(1 for p in recent_predictions if p['efficiency_rating'] == 'Medium')
    low_efficiency = sum(1 for p in recent_predictions if p['efficiency_rating'] == 'Low')
    
    # Build comprehensive report data
    report_data = {
        'total_predictions': total_predictions,
        'total_consumption': round(total_consumption, 2),
        'avg_consumption': round(avg_consumption, 2),
        'total_cost': round(total_cost, 2),
        'avg_cost': round(avg_cost, 2),
        'total_carbon_footprint': round(total_carbon, 2),
        'avg_carbon_footprint': round(avg_carbon, 2),
        'building_type_distribution': dict(building_type_dist),
        'monthly_trends': dict(monthly_trends),
        'monthly_trends_by_type': {k: dict(v) for k, v in monthly_trends_by_type.items()},
        'efficiency_distribution': {
            'high': high_efficiency,
            'medium': medium_efficiency,
            'low': low_efficiency
        },
        'top_consumers': [{'user': user, 'consumption': round(consumption, 2)} for user, consumption in top_consumers],
        'peak_months': [{'month': month, 'consumption': round(consumption, 2)} for month, consumption in peak_months],
        'recent_predictions': recent_predictions[:20]  # Show latest 20
    }
    
    return render_template('reports/energy_reports.html', report_data=report_data)

@app.route('/reports/air-quality')
@login_required
def air_quality_reports():
    # Initialize variables at the start
    city_readings = defaultdict(list)
    city_readings_json = '{}'
    
    # Helper functions (same as before)
    def get_aqi_status(aqi):
        statuses = {1: "Good", 2: "Fair", 3: "Moderate", 4: "Poor", 5: "Very Poor"}
        return statuses.get(aqi, "Unknown")

    def get_health_advice(aqi):
        if aqi == 1:
            return "Air quality is satisfactory. Perfect for outdoor activities."
        elif aqi == 2:
            return "Air quality is acceptable. Generally safe for most people."
        elif aqi == 3:
            return "Sensitive groups may experience minor breathing discomfort."
        elif aqi == 4:
            return "Everyone may experience breathing difficulties. Limit outdoor activities."
        else:
            return "Health alert! Avoid outdoor activities. Stay indoors."
    
    try:
        # Get predictions with enhanced debugging
        air_predictions = Prediction.query.filter_by(
            user_id=current_user.id,
            prediction_type='air_quality'
        ).order_by(Prediction.timestamp.desc()).all()

        print(f"🔍 DEBUG: Found {len(air_predictions)} air quality predictions")
        
        # Check if we have any predictions at all
        if not air_predictions:
            print("❌ No air quality predictions found for user!")
            return render_template('reports/air_quality_report.html', 
                                 report_data={'total_queries': 0, 'cities_monitored': 0}, 
                                 city_readings_json='{}')
        
        # Initialize other variables
        total_queries = len(air_predictions)
        cities_data = defaultdict(lambda: {
            'queries': 0, 'aqi_sum': 0, 'aqi_readings': [],
            'components': {'co': [], 'no2': [], 'pm2_5': [], 'pm10': [], 'so2': [], 'o3': []}
        })
        aqi_counts = defaultdict(int)
        daily_patterns = defaultdict(int)
        weekly_patterns = defaultdict(int)
        recent_queries = []
        health_risk_days = {'good': 0, 'moderate': 0, 'unhealthy_sensitive': 0, 'unhealthy': 0, 'very_unhealthy': 0}

        # Process each prediction with detailed debugging
        for i, pred in enumerate(air_predictions):
            try:
                print(f"🔍 Processing prediction {i+1}/{len(air_predictions)}")
                
                # Parse the stored result data
                result_data = safe_parse(pred.result)
                print(f"📄 Result data keys: {list(result_data.keys()) if result_data else 'EMPTY'}")
                print(f"📄 Raw result preview: {pred.result[:100] if pred.result else 'EMPTY'}...")
                
                if not result_data:
                    print(f"⚠️ Warning: Empty result data for prediction {pred.id}")
                    continue
                
                input_data = safe_parse(pred.input_data)
                
                city = result_data.get('city', 'Unknown')
                aqi = result_data.get('aqi')
                components = result_data.get('components', {})
                timestamp = pred.timestamp

                print(f"📍 City: {city}, AQI: {aqi}")

                # Build the query data structure
                query_data = {
                    'date': result_data.get('date', timestamp.strftime("%Y-%m-%d")),
                    'time': result_data.get('time', timestamp.strftime("%H:%M")),
                    'city': city,
                    'aqi': aqi if aqi is not None else 'N/A',
                    'status': result_data.get('status', get_aqi_status(aqi) if aqi is not None else 'Unknown'),
                    'health_advice': result_data.get('health_advice', get_health_advice(aqi) if aqi is not None else 'No data'),
                    'co': result_data.get('co', components.get('co', 'N/A')),
                    'no2': result_data.get('no2', components.get('no2', 'N/A')),
                    'pm2_5': result_data.get('pm2_5', components.get('pm2_5', 'N/A')),
                    'pm10': result_data.get('pm10', components.get('pm10', 'N/A')),
                    'so2': result_data.get('so2', components.get('so2', 'N/A')),
                    'o3': result_data.get('o3', components.get('o3', 'N/A')),
                    'latitude': result_data.get('latitude', 'N/A'),
                    'longitude': result_data.get('longitude', 'N/A')
                }
                
                recent_queries.append(query_data)
                print(f"✅ Added query for {city}")

                # Update other statistics...
                cities_data[city]['queries'] += 1
                if aqi is not None:
                    cities_data[city]['aqi_sum'] += aqi
                    cities_data[city]['aqi_readings'].append(aqi)
                    aqi_counts[aqi] += 1

                # Store components for city
                for comp_name, comp_value in components.items():
                    if comp_value is not None:
                        cities_data[city]['components'][comp_name].append(comp_value)

                # Time pattern analysis
                hour = timestamp.hour
                day_of_week = timestamp.strftime('%A')
                daily_patterns[hour] += 1
                weekly_patterns[day_of_week] += 1

                # Health risk categorization
                if aqi == 1:
                    health_risk_days['good'] += 1
                elif aqi == 2:
                    health_risk_days['moderate'] += 1
                elif aqi == 3:
                    health_risk_days['unhealthy_sensitive'] += 1
                elif aqi == 4:
                    health_risk_days['unhealthy'] += 1
                elif aqi == 5:
                    health_risk_days['very_unhealthy'] += 1

            except Exception as e:
                print(f"❌ Error parsing prediction {i+1}: {e}")
                import traceback
                print(traceback.format_exc())
                continue

        print(f"🔍 Built {len(recent_queries)} recent queries")
        
        if not recent_queries:
            print("❌ No recent queries built!")
            return render_template('reports/air_quality_report.html', 
                                 report_data={'total_queries': 0, 'cities_monitored': 0}, 
                                 city_readings_json='{}')

        # Build city_readings with debugging
        print("🔍 Building city_readings...")
        city_readings = defaultdict(list)
        for reading in recent_queries:
            city_name = reading.get('city', 'Unknown')
            city_readings[city_name].append(reading)
            print(f"📍 Added reading for city: {city_name}")

        print(f"🔍 City readings built with keys: {list(city_readings.keys())}")
        print(f"🔍 Total readings per city: {{city: len(readings) for city, readings in city_readings.items()}}")

        # Convert to JSON with debugging
        try:
            city_readings_dict = dict(city_readings)
            city_readings_json = json.dumps(clean_for_json(city_readings_dict))
            print(f"✅ Generated city_readings_json with length: {len(city_readings_json)}")
            print(f"📄 Sample JSON: {city_readings_json[:200]}...")
        except Exception as e:
            print(f"❌ Error creating JSON: {e}")
            city_readings_json = '{}'

        # Build the rest of the report data (abbreviated for debugging)
        total_aqi = sum(aqi_counts[i] * i for i in aqi_counts)
        valid_aqi_count = sum(aqi_counts.values())
        avg_aqi = round(total_aqi / valid_aqi_count, 2) if valid_aqi_count > 0 else 0
        
        # City analysis
        city_analysis = []
        for city, data in cities_data.items():
            if data['queries'] > 0:
                avg_city_aqi = data['aqi_sum'] / len(data['aqi_readings']) if data['aqi_readings'] else 0
                city_analysis.append({
                    'city': city,
                    'queries': data['queries'],
                    'avg_aqi': round(avg_city_aqi, 2),
                    'aqi_trend': 'improving' if len(data['aqi_readings']) > 1 and data['aqi_readings'][-1] < data['aqi_readings'][0] else 'worsening',
                    'risk_level': get_aqi_status(int(avg_city_aqi)) if avg_city_aqi > 0 else 'Unknown'
                })

        city_analysis.sort(key=lambda x: (x['queries'], x['avg_aqi']), reverse=True)

        # Build minimal report data for testing
        report_data = {
            'total_queries': total_queries,
            'cities_monitored': len(cities_data),
            'avg_aqi': avg_aqi,
            'city_analysis': city_analysis,
            'recent_queries': recent_queries[:20],
            'aqi_distribution': {},
            'daily_patterns': {},
            'weekly_patterns': {},
            'health_risk_distribution': {},
            'best_air_days': [],
            'worst_air_days': [],
            'recommendations': [],
            'chart_data': {'aqi_labels': [], 'aqi_values': [], 'hourly_labels': [], 'hourly_values': []},
            'city_readings': dict(city_readings)
        }

    except Exception as e:
        print(f"❌ Major error in air_quality_reports: {e}")
        import traceback
        print(traceback.format_exc())
        
        report_data = {
            'total_queries': 0,
            'cities_monitored': 0,
            'avg_aqi': 0,
            'city_analysis': [],
            'recent_queries': [],
            'aqi_distribution': {},
            'daily_patterns': {},
            'weekly_patterns': {},
            'health_risk_distribution': {},
            'best_air_days': [],
            'worst_air_days': [],
            'recommendations': [],
            'chart_data': {'aqi_labels': [], 'aqi_values': [], 'hourly_labels': [], 'hourly_values': []},
            'city_readings': {}
        }
        city_readings_json = '{}'

    print(f"🎯 Final city_readings_json length: {len(city_readings_json)}")
    return render_template('reports/air_quality_report.html', 
                         report_data=report_data, 
                         city_readings_json=city_readings_json)


#Environmental Agency Reports
@app.route('/environmental/report-violation', methods=['GET', 'POST'])
@login_required
def report_violation():
    if request.method == 'POST':
        try:
            violation_data = {
                'reported_by': current_user.id,
                'violation_type': request.form.get('violation_type'),
                'severity': request.form.get('severity'),
                'location': request.form.get('location'),
                'latitude': float(request.form.get('latitude')) if request.form.get('latitude') else None,
                'longitude': float(request.form.get('longitude')) if request.form.get('longitude') else None,
                'description': request.form.get('description'),
                'evidence_data': request.form.get('evidence_data')
            }
            
            new_violation = EnvironmentalViolation(**violation_data)
            db.session.add(new_violation)
            db.session.commit()
            
            flash('Environmental violation reported successfully. Thank you for helping protect our environment!', 'success')
            return redirect(url_for('report_violation'))
            
        except Exception as e:
            db.session.rollback()
            flash('Error reporting violation. Please try again.', 'error')
            print(f"Violation reporting error: {e}")
    
    return render_template('environmental/report_violation.html')

@app.route('/environmental/manage-violations')
@login_required
def manage_violations():
    if current_user.role != 'environmental':
        flash('Access denied. Environmental agency access required.', 'danger')
        return redirect(url_for('dashboard'))
    
    # Get filter parameters
    status_filter = request.args.get('status', 'all')
    violation_type_filter = request.args.get('type', 'all')
    severity_filter = request.args.get('severity', 'all')
    
    # Base query
    query = EnvironmentalViolation.query
    
    # Apply filters
    if status_filter != 'all':
        query = query.filter(EnvironmentalViolation.status == status_filter)
    if violation_type_filter != 'all':
        query = query.filter(EnvironmentalViolation.violation_type == violation_type_filter)
    if severity_filter != 'all':
        query = query.filter(EnvironmentalViolation.severity == severity_filter)
    
    violations = query.order_by(EnvironmentalViolation.reported_at.desc()).all()
    
    return render_template('environmental/manage_violations.html', 
                         violations=violations,
                         current_filters={
                             'status': status_filter,
                             'type': violation_type_filter,
                             'severity': severity_filter
                         })

@app.route('/environmental/update-violation/<int:violation_id>', methods=['POST'])
@login_required
def update_violation(violation_id):
    if current_user.role != 'environmental':
        flash('Access denied. Environmental agency access required.', 'danger')
        return redirect(url_for('dashboard'))
    
    violation = EnvironmentalViolation.query.get_or_404(violation_id)
    
    try:
        violation.status = request.form.get('status')
        violation.assigned_to = current_user.id
        violation.investigation_notes = request.form.get('investigation_notes')
        violation.resolution_notes = request.form.get('resolution_notes')
        
        if violation.status == 'resolved':
            violation.resolved_at = get_ist_now()
        
        db.session.commit()
        flash('Violation updated successfully!', 'success')
        
    except Exception as e:
        db.session.rollback()
        flash('Error updating violation. Please try again.', 'error')
        print(f"Violation update error: {e}")
    
    return redirect(url_for('manage_violations'))


@app.route('/reports/environmental')
@login_required
def environmental_reports():
    if current_user.role != 'environmental':
        flash('Access denied. Environmental agency access required.', 'danger')
        return redirect(url_for('dashboard'))
    
    # Get environmental violations statistics
    total_violations = EnvironmentalViolation.query.count()
    pending_violations = EnvironmentalViolation.query.filter_by(status='reported').count()
    investigating_violations = EnvironmentalViolation.query.filter_by(status='investigating').count()
    resolved_violations = EnvironmentalViolation.query.filter_by(status='resolved').count()
    
    # Get violations by type
    violation_types = db.session.query(
        EnvironmentalViolation.violation_type,
        db.func.count(EnvironmentalViolation.id)
    ).group_by(EnvironmentalViolation.violation_type).all()
    
    # Get violations by severity
    severity_distribution = db.session.query(
        EnvironmentalViolation.severity,
        db.func.count(EnvironmentalViolation.id)
    ).group_by(EnvironmentalViolation.severity).all()
    
    # Get recent violations
    recent_violations = EnvironmentalViolation.query.order_by(
        EnvironmentalViolation.reported_at.desc()
    ).limit(10).all()
    
    # Get air quality data from predictions (existing functionality)
    air_quality_predictions = Prediction.query.filter_by(
        prediction_type='air_quality'
    ).order_by(Prediction.timestamp.desc()).limit(20).all()
    
    # Process air quality data for environmental analysis
    city_air_quality = defaultdict(list)
    for pred in air_quality_predictions:
        result_data = safe_parse(pred.result)
        city = result_data.get('city', 'Unknown')
        aqi = result_data.get('aqi')
        if aqi:
            city_air_quality[city].append({
                'aqi': aqi,
                'date': pred.timestamp.strftime('%Y-%m-%d'),
                'status': 'Poor' if aqi >= 4 else 'Moderate' if aqi == 3 else 'Good'
            })
    
    report_data = {
        'total_violations': total_violations,
        'pending_violations': pending_violations,
        'investigating_violations': investigating_violations,
        'resolved_violations': resolved_violations,
        'violation_types': dict(violation_types),
        'severity_distribution': dict(severity_distribution),
        'recent_violations': recent_violations,
        'city_air_quality': dict(city_air_quality)
    }
    
    return render_template('reports/environmental_reports.html', report_data=report_data)

@app.route('/environmental/city-air-quality/<city_name>')
@login_required
def city_air_quality_details(city_name):
    if current_user.role != 'environmental':
        flash('Access denied. Environmental agency access required.', 'danger')
        return redirect(url_for('dashboard'))
    
    # Get all air quality predictions for this city
    air_predictions = Prediction.query.filter_by(prediction_type='air_quality').all()
    
    # Filter predictions for the specific city
    city_readings = []
    for pred in air_predictions:
        result_data = safe_parse(pred.result)
        if result_data.get('city', '').lower() == city_name.lower():
            # Helper functions for processing
            def get_aqi_status(aqi):
                statuses = {1: "Good", 2: "Fair", 3: "Moderate", 4: "Poor", 5: "Very Poor"}
                return statuses.get(aqi, "Unknown")
            
            def get_health_advice(aqi):
                if aqi == 1:
                    return "Air quality is satisfactory. Perfect for outdoor activities."
                elif aqi == 2:
                    return "Air quality is acceptable. Generally safe for most people."
                elif aqi == 3:
                    return "Sensitive groups may experience minor breathing discomfort."
                elif aqi == 4:
                    return "Everyone may experience breathing difficulties. Limit outdoor activities."
                else:
                    return "Health alert! Avoid outdoor activities. Stay indoors."
            
            aqi = result_data.get('aqi')
            components = result_data.get('components', {})
            
            reading = {
                'date': pred.timestamp.strftime('%Y-%m-%d'),
                'time': pred.timestamp.strftime('%H:%M'),
                'datetime': pred.timestamp.strftime('%B %d, %Y at %I:%M %p'),
                'aqi': aqi,
                'status': get_aqi_status(aqi) if aqi else 'Unknown',
                'health_advice': get_health_advice(aqi) if aqi else 'No data available',
                'components': {
                    'co': components.get('co', 'N/A'),
                    'no2': components.get('no2', 'N/A'),
                    'pm2_5': components.get('pm2_5', 'N/A'),
                    'pm10': components.get('pm10', 'N/A'),
                    'so2': components.get('so2', 'N/A'),
                    'o3': components.get('o3', 'N/A')
                },
                'latitude': result_data.get('latitude', 'N/A'),
                'longitude': result_data.get('longitude', 'N/A'),
                'user': pred.user.username
            }
            city_readings.append(reading)
    
    if not city_readings:
        flash(f'No air quality data found for {city_name}.', 'warning')
        return redirect(url_for('environmental_reports'))
    
    # Sort by most recent first
    city_readings.sort(key=lambda x: x['datetime'], reverse=True)
    
    # Calculate statistics
    aqi_values = [r['aqi'] for r in city_readings if r['aqi'] is not None]
    stats = {
        'total_readings': len(city_readings),
        'avg_aqi': round(sum(aqi_values) / len(aqi_values), 2) if aqi_values else 0,
        'latest_aqi': city_readings[0]['aqi'] if city_readings else None,
        'latest_status': city_readings[0]['status'] if city_readings else 'Unknown',
        'date_range': {
            'from': city_readings[-1]['date'] if city_readings else None,
            'to': city_readings[0]['date'] if city_readings else None
        }
    }
    
    return render_template('environmental/city_air_quality_details.html', 
                         city_name=city_name.title(), 
                         readings=city_readings, 
                         stats=stats)

@app.route('/reports/financial')
@login_required
def financial_reports():
    if current_user.role != 'financial':
        flash('Access denied. Financial institution access required.', 'danger')
        return redirect(url_for('dashboard'))
    
    # Get recent loan and crypto predictions (relevant for financial institutions)
    financial_types = ['loan', 'crypto']
    recent_predictions = Prediction.query.filter(
        Prediction.prediction_type.in_(financial_types)
    ).order_by(Prediction.timestamp.desc()).limit(50).all()
    
    # Initialize counters
    total_predictions = len(recent_predictions)
    type_counts = {'loan': 0, 'crypto': 0}
    risk_levels = {'low': 0, 'medium': 0, 'high': 0}
    processed_predictions = []
    
    # Process predictions for display
    for pred in recent_predictions:
        try:
            result_data = safe_parse(pred.result)
            input_data = safe_parse(pred.input_data)
            
            type_counts[pred.prediction_type] += 1
            
            # Create display entry
            entry = {
                'id': pred.id,
                'date': pred.timestamp.strftime('%Y-%m-%d'),
                'time': pred.timestamp.strftime('%H:%M'),
                'type': pred.prediction_type.title(),
                'user': pred.user.username,
                'summary': ''
            }
            
            # Add type-specific information
            if pred.prediction_type == 'loan':
                risk_level = result_data.get('risk_level', 'Unknown')
                probability = result_data.get('default_probability', 0)
                
                # Count risk levels
                if 'low' in risk_level.lower():
                    risk_levels['low'] += 1
                elif 'medium' in risk_level.lower():
                    risk_levels['medium'] += 1
                elif 'high' in risk_level.lower():
                    risk_levels['high'] += 1
                
                # Get loan amount from input
                loan_amount = input_data.get('loan_amount', 'N/A')
                if isinstance(loan_amount, (int, float)):
                    loan_amount = f"₹{format_number(loan_amount)}"
                
                entry['summary'] = f"Amount: {loan_amount} | Risk: {risk_level} | Probability: {probability:.2%}" if isinstance(probability, (int, float)) else f"Amount: {loan_amount} | Risk: {risk_level}"
                entry['status'] = 'High Risk' if 'high' in risk_level.lower() else 'Medium Risk' if 'medium' in risk_level.lower() else 'Low Risk'
                
            elif pred.prediction_type == 'crypto':
                symbol = result_data.get('crypto_symbol', 'N/A')
                current_price = result_data.get('current_price', 0)
                
                # FIX: Better predicted price extraction
                predicted_price = result_data.get('predicted_price')
                
                # If predicted_price is None, try to get it from main_price or predictions array
                if predicted_price is None:
                    predicted_price = result_data.get('main_price')
                    
                # If still None, try to get from predictions list (for multi-day predictions)
                if predicted_price is None and result_data.get('predictions'):
                    predictions_list = result_data['predictions']
                    if predictions_list and isinstance(predictions_list, list):
                        # Get the last prediction
                        predicted_price = predictions_list[-1].get('predicted_price')
                
                # Convert to float and validate
                try:
                    current_price = float(current_price) if current_price else 0
                    predicted_price = float(predicted_price) if predicted_price else 0
                except (ValueError, TypeError):
                    current_price = 0
                    predicted_price = 0
                
                # Only show valid predictions (avoid divide by zero and null predictions)
                if current_price > 0 and predicted_price > 0:
                    change = ((predicted_price - current_price) / current_price) * 100
                    entry['summary'] = f"{symbol}: ₹{current_price:,.2f} → ₹{predicted_price:,.2f} ({change:+.1f}%)"
                    entry['status'] = 'Bullish' if change > 0 else 'Bearish' if change < 0 else 'Neutral'
                else:
                    # Handle cases where data is incomplete
                    if current_price > 0:
                        entry['summary'] = f"{symbol}: Current ₹{current_price:,.2f} | Prediction pending"
                    else:
                        entry['summary'] = f"{symbol}: Price data unavailable"
                    entry['status'] = 'Unknown'
            
            processed_predictions.append(entry)
            
        except Exception as e:
            print(f"Error processing prediction {pred.id}: {e}")
            continue
    
    # Calculate summary statistics
    report_data = {
        'total_predictions': total_predictions,
        'loan_predictions': type_counts['loan'],
        'crypto_predictions': type_counts['crypto'],
        'risk_distribution': risk_levels,
        'recent_predictions': processed_predictions[:20]  # Show latest 20
    }
    
    return render_template('reports/financial_reports.html', report_data=report_data)




# Feedback Routes
@app.route('/feedback', methods=['GET', 'POST'])
@login_required
def submit_feedback():
    if request.method == 'POST':
        try:
            feedback_data = {
                'user_id': current_user.id,
                'prediction_type': request.form.get('prediction_type'),
                'rating': int(request.form.get('rating')),
                'subject': request.form.get('subject'),
                'message': request.form.get('message'),
                'feedback_type': request.form.get('feedback_type', 'general')
            }
            
            new_feedback = Feedback(**feedback_data)
            db.session.add(new_feedback)
            db.session.commit()
            
            flash('Thank you for your feedback! We appreciate your input.', 'success')
            # Use redirect to the same page to show the flash message
            return redirect(url_for('submit_feedback'))
            
        except Exception as e:
            db.session.rollback()  # Add rollback for failed transactions
            flash('An error occurred while submitting your feedback. Please try again.', 'error')
            print(f"Feedback submission error: {e}")
            return redirect(url_for('submit_feedback'))
            
    return render_template('feedback/submit_feedback.html')


@app.route('/feedback/admin')
@login_required
def admin_feedback():
    if current_user.role != 'admin':
        flash('Access denied. Admin privileges required.')
        return redirect(url_for('dashboard'))
    
    # Get filter parameters
    status_filter = request.args.get('status', 'all')
    feedback_type_filter = request.args.get('type', 'all')
    rating_filter = request.args.get('rating', 'all')
    
    # Base query
    query = Feedback.query
    
    # Apply filters
    if status_filter != 'all':
        query = query.filter(Feedback.status == status_filter)
    if feedback_type_filter != 'all':
        query = query.filter(Feedback.feedback_type == feedback_type_filter)
    if rating_filter != 'all':
        query = query.filter(Feedback.rating == int(rating_filter))
    
    # Get paginated results
    page = request.args.get('page', 1, type=int)
    feedbacks = query.order_by(Feedback.created_at.desc()).paginate(
        page=page, per_page=10, error_out=False
    )
    
    # Calculate statistics
    total_feedbacks = Feedback.query.count()
    avg_rating = db.session.query(db.func.avg(Feedback.rating)).scalar()
    avg_rating = round(avg_rating, 2) if avg_rating else 0
    
    status_counts = {
        'open': Feedback.query.filter_by(status='open').count(),
        'in_progress': Feedback.query.filter_by(status='in_progress').count(),
        'resolved': Feedback.query.filter_by(status='resolved').count(),
        'closed': Feedback.query.filter_by(status='closed').count()
    }
    
    rating_distribution = {}
    for i in range(1, 6):
        rating_distribution[i] = Feedback.query.filter_by(rating=i).count()
    
    stats = {
        'total_feedbacks': total_feedbacks,
        'avg_rating': avg_rating,
        'status_counts': status_counts,
        'rating_distribution': rating_distribution
    }
    
    return render_template('feedback/admin_feedback.html', 
                         feedbacks=feedbacks, 
                         stats=stats,
                         current_filters={
                             'status': status_filter,
                             'type': feedback_type_filter,
                             'rating': rating_filter
                         })


@app.route('/feedback/delete/<int:feedback_id>', methods=['POST'])
@login_required
def delete_feedback(feedback_id):
    if current_user.role != 'admin':
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('dashboard'))
    
    feedback = Feedback.query.get_or_404(feedback_id)
    
    try:
        # Store feedback info for flash message
        feedback_subject = feedback.subject
        feedback_user = feedback.user.username
        
        db.session.delete(feedback)
        db.session.commit()
        
        flash(f'Successfully deleted feedback "{feedback_subject}" from user {feedback_user}.', 'success')
        
    except Exception as e:
        db.session.rollback()
        flash('Error deleting feedback. Please try again.', 'error')
        print(f"Feedback deletion error: {e}")
    
    return redirect(url_for('admin_feedback'))


@app.route('/feedback/bulk-delete', methods=['POST'])
@login_required
def bulk_delete_feedback():
    if current_user.role != 'admin':
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('dashboard'))
    
    feedback_ids = request.form.getlist('feedback_ids')
    
    if not feedback_ids:
        flash('No feedback selected for deletion.', 'warning')
        return redirect(url_for('admin_feedback'))
    
    try:
        deleted_count = 0
        for feedback_id in feedback_ids:
            feedback = Feedback.query.get(int(feedback_id))
            if feedback:
                db.session.delete(feedback)
                deleted_count += 1
        
        db.session.commit()
        flash(f'Successfully deleted {deleted_count} feedback entries.', 'success')
        
    except Exception as e:
        db.session.rollback()
        flash('Error deleting feedback entries. Please try again.', 'error')
        print(f"Bulk feedback deletion error: {e}")
    
    return redirect(url_for('admin_feedback'))


@app.route('/feedback/respond/<int:feedback_id>', methods=['POST'])
@login_required
def respond_to_feedback(feedback_id):
    if current_user.role != 'admin':
        flash('Access denied. Admin privileges required.')
        return redirect(url_for('dashboard'))
    
    feedback = Feedback.query.get_or_404(feedback_id)
    
    try:
        feedback.admin_response = request.form.get('admin_response')
        feedback.status = request.form.get('status', 'in_progress')
        feedback.admin_id = current_user.id
        feedback.updated_at = get_ist_now()  # Changed to use IST
        
        db.session.commit()
        flash('Response added successfully!', 'success')
        
    except Exception as e:
        flash('Error adding response. Please try again.', 'error')
        print(f"Admin response error: {e}")
    
    return redirect(url_for('admin_feedback'))


@app.route('/feedback/my-feedback')
@login_required
def my_feedback():
    """User's own feedback history"""
    feedbacks = Feedback.query.filter_by(user_id=current_user.id).order_by(Feedback.created_at.desc()).all()
    return render_template('feedback/my_feedback.html', feedbacks=feedbacks)


# Admin routes
@app.route('/admin', methods=['GET', 'POST'])
@login_required
def admin_dashboard():
    if current_user.role != 'admin':
        flash('Access denied: Admin privileges required')
        return redirect(url_for('dashboard'))

    users = User.query.all()
    predictions_query = Prediction.query.join(User)

    # Filters
    username = request.args.get('username')
    prediction_type = request.args.get('type')
    start_date = request.args.get('start')
    end_date = request.args.get('end')

    if username:
        predictions_query = predictions_query.filter(User.username.ilike(f"%{username}%"))
    if prediction_type:
        predictions_query = predictions_query.filter(Prediction.prediction_type == prediction_type)
    if start_date:
        predictions_query = predictions_query.filter(Prediction.timestamp >= start_date)
    if end_date:
        predictions_query = predictions_query.filter(Prediction.timestamp <= end_date)

    predictions = predictions_query.order_by(Prediction.timestamp.desc()).all()

    return render_template(
        'addAdmin.html',
        users=users,
        predictions=predictions,
        filters={
            'username': username or '',
            'type': prediction_type or '',
            'start': start_date or '',
            'end': end_date or ''
        }
    )

# Admin Panel - View Users
@app.route('/admin/users')
@login_required
def manage_users():
    if current_user.role != 'admin':
        flash('Access denied: Admin privileges required.', 'danger')
        return redirect(url_for('dashboard'))

    users = User.query.all()
    return render_template('admin/manage_users.html', users=users)

# Change User Role
@app.route('/admin/change_role/<int:user_id>', methods=['POST'])
@login_required
def change_user_role(user_id):
    if current_user.role != 'admin':
        flash('Access denied.', 'danger')
        return redirect(url_for('dashboard'))

    new_role = request.form.get('new_role')
    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        flash('You cannot change your own role.', 'warning')
    else:
        user.role = new_role
        db.session.commit()
        flash(f"Updated role for {user.username} to {new_role}.", 'success')

    return redirect(url_for('manage_users'))

# Delete User
@app.route('/admin/delete_user/<int:user_id>', methods=['POST'])
@login_required
def delete_user(user_id):
    if current_user.role != 'admin':
        flash('Access denied.', 'danger')
        return redirect(url_for('dashboard'))

    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        flash('You cannot delete yourself.', 'warning')
    else:
        Prediction.query.filter_by(user_id=user.id).delete()
        db.session.delete(user)
        db.session.commit()
        flash(f"Deleted user {user.username} and their predictions.", 'success')

    return redirect(url_for('manage_users'))


@app.route('/admin/delete_predictions', methods=['POST'])
@login_required
def delete_all_predictions():
    if current_user.role != 'admin':
        flash("Access denied: Admin privileges required", "danger")
        return redirect(url_for('dashboard'))

    try:
        deleted = Prediction.query.delete()
        db.session.commit()
        flash(f"Successfully deleted {deleted} predictions.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"An error occurred: {str(e)}", "danger")
    
    return redirect(url_for('dashboard'))


@app.route('/admin/delete_predictions/crypto', methods=['POST'])
@login_required
def delete_crypto_predictions():
    if current_user.role != 'admin':
        flash('Access denied: Admin privileges required', 'danger')
        return redirect(url_for('dashboard'))

    try:
        deleted = Prediction.query.filter_by(prediction_type='crypto').delete()
        db.session.commit()
        flash(f"Successfully deleted {deleted} crypto predictions.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"An error occurred: {str(e)}", "danger")
    return redirect(url_for('dashboard'))


@app.route('/admin/delete_predictions/loan', methods=['POST'])
@login_required
def delete_loan_predictions():
    if current_user.role != 'admin':
        flash('Access denied: Admin privileges required', 'danger')
        return redirect(url_for('dashboard'))

    try:
        deleted = Prediction.query.filter_by(prediction_type='loan').delete()
        db.session.commit()
        flash(f"Successfully deleted {deleted} loan predictions.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"An error occurred: {str(e)}", "danger")
    return redirect(url_for('dashboard'))

@app.route('/admin/delete_predictions/energy', methods=['POST'])
@login_required
def delete_energy_predictions():
    if current_user.role != 'admin':
        flash('Access denied: Admin privileges required', 'danger')
        return redirect(url_for('dashboard'))

    try:
        deleted = Prediction.query.filter_by(prediction_type='energy').delete()
        db.session.commit()
        flash(f"Successfully deleted {deleted} energy predictions.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"An error occurred: {str(e)}", "danger")
    
    return redirect(url_for('dashboard'))

@app.route('/admin/delete_predictions/air-quality', methods=['POST'])
@login_required
def delete_air_quality_predictions():
    if current_user.role != 'admin':
        flash('Access denied: Admin privileges required', 'danger')
        return redirect(url_for('dashboard'))

    try:
        deleted = Prediction.query.filter_by(prediction_type='air_quality').delete()
        db.session.commit()
        flash(f"Successfully deleted {deleted} Air Quality Data.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"An error occurred: {str(e)}", "danger")
    
    return redirect(url_for('dashboard'))


# Broadcast Routes

@app.route('/admin/broadcast', methods=['GET', 'POST'])
@login_required
def admin_broadcast():
    if current_user.role != 'admin':
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        try:
            title = request.form.get('title')
            message = request.form.get('message')
            priority = request.form.get('priority', 'normal')
            
            if not title or not message:
                flash('Title and message are required.', 'error')
                return redirect(url_for('admin_broadcast'))
            
            new_broadcast = Broadcast(
                title=title,
                message=message,
                created_by=current_user.id,
                priority=priority
            )
            
            db.session.add(new_broadcast)
            db.session.commit()
            
            flash(f'Broadcast message "{title}" sent successfully to all users!', 'success')
            return redirect(url_for('admin_broadcasts'))
            
        except Exception as e:
            db.session.rollback()
            flash('Error sending broadcast message. Please try again.', 'error')
            print(f"Broadcast creation error: {e}")
    
    return render_template('admin/broadcast.html')

@app.route('/admin/broadcasts')
@login_required
def admin_broadcasts():
    if current_user.role != 'admin':
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('dashboard'))

    # Get all broadcasts with read statistics
    broadcasts = []
    all_broadcasts = Broadcast.query.order_by(Broadcast.created_at.desc()).all()
    total_users = User.query.filter(User.role != 'admin').count()

    # Convert SQLAlchemy objects to serializable dictionaries
    for broadcast in all_broadcasts:
        read_count = BroadcastRead.query.filter_by(broadcast_id=broadcast.id).count()
        
        # Create a serializable dictionary instead of using raw SQLAlchemy objects
        broadcast_data = {
            'broadcast': {
                'id': broadcast.id,
                'title': broadcast.title,
                'message': broadcast.message,
                'created_at': broadcast.created_at.strftime('%Y-%m-%d %H:%M:%S'),
                'priority': broadcast.priority,
                'is_active': broadcast.is_active
            },
            'read_count': read_count,
            'total_users': total_users,
            'read_percentage': round((read_count / total_users * 100), 1) if total_users > 0 else 0
        }
        broadcasts.append(broadcast_data)

    return render_template('admin/broadcasts.html', broadcasts=broadcasts)

@app.route('/broadcasts')
@login_required
def view_broadcasts():
    if current_user.role == 'admin':
        return redirect(url_for('admin_broadcasts'))

    # Get all active broadcasts
    broadcasts_query = Broadcast.query.filter_by(is_active=True).order_by(Broadcast.created_at.desc()).all()

    # Check which broadcasts the user has read
    read_broadcast_ids = {br.broadcast_id for br in current_user.broadcast_reads}

    broadcast_data = []
    for broadcast in broadcasts_query:
        # Convert to serializable dictionary
        broadcast_info = {
            'broadcast': {
                'id': broadcast.id,
                'title': broadcast.title,
                'message': broadcast.message,
                'created_at': broadcast.created_at.strftime('%Y-%m-%d %H:%M:%S'),
                'priority': broadcast.priority,
                'is_active': broadcast.is_active
            },
            'is_read': broadcast.id in read_broadcast_ids
        }
        broadcast_data.append(broadcast_info)

    return render_template('broadcasts/view_broadcasts.html', broadcasts=broadcast_data)


@app.route('/broadcast/<int:broadcast_id>/read', methods=['POST'])
@login_required
def mark_broadcast_read(broadcast_id):
    if current_user.role == 'admin':
        return {'status': 'success'}  # Admins don't need to mark as read
    
    try:
        # Check if already marked as read
        existing_read = BroadcastRead.query.filter_by(
            broadcast_id=broadcast_id,
            user_id=current_user.id
        ).first()
        
        if not existing_read:
            new_read = BroadcastRead(
                broadcast_id=broadcast_id,
                user_id=current_user.id
            )
            db.session.add(new_read)
            db.session.commit()
        
        return {'status': 'success'}
    except Exception as e:
        db.session.rollback()
        print(f"Error marking broadcast as read: {e}")
        return {'status': 'error'}

@app.route('/api/unread-broadcasts-count')
@login_required
def get_unread_broadcasts_count():
    if current_user.role == 'admin':
        return {'count': 0}  # Admins don't have unread messages
    
    try:
        # Get total active broadcasts
        total_broadcasts = Broadcast.query.filter_by(is_active=True).count()
        
        # Get broadcasts this user has read
        read_broadcasts = BroadcastRead.query.filter_by(user_id=current_user.id).count()
        
        unread_count = total_broadcasts - read_broadcasts
        return {'count': max(0, unread_count)}
    except Exception as e:
        print(f"Error getting unread count: {e}")
        return {'count': 0}

@app.route('/admin/broadcast/<int:broadcast_id>/toggle', methods=['POST'])
@login_required
def toggle_broadcast_status(broadcast_id):
    if current_user.role != 'admin':
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('dashboard'))
    
    broadcast = Broadcast.query.get_or_404(broadcast_id)
    try:
        broadcast.is_active = not broadcast.is_active
        db.session.commit()
        
        status = "activated" if broadcast.is_active else "deactivated"
        flash(f'Broadcast "{broadcast.title}" has been {status}.', 'success')
    except Exception as e:
        db.session.rollback()
        flash('Error updating broadcast status.', 'error')
        print(f"Broadcast toggle error: {e}")
    
    return redirect(url_for('admin_broadcasts'))

@app.route('/admin/broadcast/<int:broadcast_id>/delete', methods=['POST'])
@login_required
def delete_broadcast(broadcast_id):
    if current_user.role != 'admin':
        flash('Access denied. Admin privileges required.', 'danger')
        return redirect(url_for('dashboard'))
    
    broadcast = Broadcast.query.get_or_404(broadcast_id)
    try:
        title = broadcast.title
        db.session.delete(broadcast)
        db.session.commit()
        flash(f'Broadcast "{title}" has been deleted.', 'success')
    except Exception as e:
        db.session.rollback()
        flash('Error deleting broadcast.', 'error')
        print(f"Broadcast deletion error: {e}")
    
    return redirect(url_for('admin_broadcasts'))


@app.route('/admin/export_predictions')
@login_required
def export_predictions():
    if current_user.role != 'admin':
        flash('Access denied.', 'danger')
        return redirect(url_for('dashboard'))

    # Start building query
    predictions_query = Prediction.query.join(User)

    # Apply filters from query params
    username = request.args.get('username')
    prediction_type = request.args.get('type')
    start_date = request.args.get('start')
    end_date = request.args.get('end')

    if username:
        predictions_query = predictions_query.filter(User.username.ilike(f"%{username}%"))
    if prediction_type:
        predictions_query = predictions_query.filter(Prediction.prediction_type == prediction_type)
    if start_date:
        predictions_query = predictions_query.filter(Prediction.timestamp >= start_date)
    if end_date:
        predictions_query = predictions_query.filter(Prediction.timestamp <= end_date)

    predictions = predictions_query.add_columns(
        Prediction.id, User.username, Prediction.prediction_type,
        Prediction.input_data, Prediction.result, Prediction.timestamp
    ).all()

    # Write to CSV
    import csv
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['ID', 'Username', 'Type', 'Input', 'Result', 'Timestamp'])

    for row in predictions:
        writer.writerow([row.id, row.username, row.prediction_type, row.input_data, row.result, row.timestamp])

    output.seek(0)
    from flask import Response
    return Response(
        output,
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=filtered_predictions.csv'}
    )


if __name__ == '__main__':
    with app.app_context():
        db.create_all()  # Create database tables if they don't exist
        from werkzeug.security import generate_password_hash

        admin_username = 'admin'
        admin_email = 'admin@example.com'
        new_admin_password = 'admin'  # <-- Change this to whatever admin password to initialize

        existing_admin = User.query.filter_by(username=admin_username).first()
        if not existing_admin:
            # Create new admin
            admin_user = User(
                username=admin_username,
                email=admin_email,
                password_hash=generate_password_hash(new_admin_password),
                role='admin'
            )
            db.session.add(admin_user)
            db.session.commit()
            print("Admin user created.")
        else:
            # Update existing admin's password
            existing_admin.password_hash = generate_password_hash(new_admin_password)
            db.session.commit()
            print("Admin password updated.")
    app.run(debug=True)