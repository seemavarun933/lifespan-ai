"""
Database Manager for Healthcare AI
Supports MySQL as primary database and SQLite as fallback.
Handles all CRUD operations for predictions.
"""

import os
import json
import sqlite3
from datetime import datetime


class DatabaseManager:
    def __init__(self, use_mysql=True, mysql_config=None):
        """
        Initialize database manager.
        Args:
            use_mysql: Whether to try MySQL first
            mysql_config: dict with host, user, password, database keys
        """
        self.use_mysql = use_mysql
        self.mysql_config = mysql_config or {
            'host': os.environ.get('MYSQL_HOST', 'localhost'),
            'user': os.environ.get('MYSQL_USER', 'root'),
            'password': os.environ.get('MYSQL_PASSWORD', ''),
            'database': os.environ.get('MYSQL_DATABASE', 'healthcare_ai')
        }
        self.connection_type = None  # 'mysql' or 'sqlite'
        self.sqlite_path = os.path.join(os.path.dirname(__file__), 'healthcare_ai.db')
        self._initialize()

    def _initialize(self):
        """Try MySQL first, fall back to SQLite."""
        if self.use_mysql:
            try:
                import mysql.connector
                conn = mysql.connector.connect(**self.mysql_config)
                conn.close()
                self.connection_type = 'mysql'
                self._init_mysql()
                print("[OK] Connected to MySQL database")
                return
            except Exception as e:
                print(f"[WARN] MySQL connection failed: {e}")
                print("[INFO] Falling back to SQLite...")

        self.connection_type = 'sqlite'
        self._init_sqlite()
        print("[OK] Using SQLite database")

    def _init_mysql(self):
        """Initialize MySQL tables by executing schema.sql."""
        schema_path = os.path.join(os.path.dirname(__file__), 'schema.sql')
        try:
            import mysql.connector
            # First connect without specifying a database to create it if needed
            config_no_db = {k: v for k, v in self.mysql_config.items() if k != 'database'}
            conn = mysql.connector.connect(**config_no_db)
            cursor = conn.cursor()

            if os.path.exists(schema_path):
                with open(schema_path, 'r') as f:
                    schema_sql = f.read()
                # Execute each statement separately
                for statement in schema_sql.split(';'):
                    statement = statement.strip()
                    if statement and not statement.startswith('--'):
                        try:
                            cursor.execute(statement)
                        except mysql.connector.Error:
                            pass  # Table may already exist, skip

            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            print(f"⚠️ MySQL schema initialization warning: {e}")

    def _init_sqlite(self):
        """Initialize SQLite tables with equivalent schema (TEXT instead of JSON)."""
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                -- Personal Information
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                height REAL,
                weight REAL,
                bmi REAL NOT NULL,

                -- Vital Signs
                systolic_bp INTEGER NOT NULL,
                diastolic_bp INTEGER NOT NULL,
                cholesterol REAL NOT NULL,
                blood_sugar REAL NOT NULL,
                heart_rate INTEGER NOT NULL,

                -- Lifestyle
                smoking_status TEXT NOT NULL,
                alcohol_consumption TEXT NOT NULL,
                exercise_hours REAL NOT NULL,
                diet_quality INTEGER NOT NULL,
                sleep_hours REAL NOT NULL,
                stress_level INTEGER NOT NULL,

                -- Medical History
                family_heart_disease INTEGER DEFAULT 0,
                family_cancer INTEGER DEFAULT 0,
                family_diabetes INTEGER DEFAULT 0,
                existing_conditions TEXT,

                -- Prediction Results
                predicted_lifespan REAL NOT NULL,
                health_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                risk_factors TEXT,
                recommendations TEXT
            )
        ''')

        # Create indexes
        cursor.execute(
            'CREATE INDEX IF NOT EXISTS idx_session_id ON predictions (session_id)'
        )
        cursor.execute(
            'CREATE INDEX IF NOT EXISTS idx_created_at ON predictions (created_at)'
        )

        conn.commit()
        conn.close()

    def _get_connection(self):
        """Get a database connection."""
        if self.connection_type == 'mysql':
            import mysql.connector
            return mysql.connector.connect(**self.mysql_config)
        else:
            conn = sqlite3.connect(self.sqlite_path)
            conn.row_factory = sqlite3.Row
            return conn

    def save_prediction(self, data: dict) -> int:
        """
        Save a prediction to the database.
        Args:
            data: dict containing all form fields plus prediction results.
        Returns:
            The inserted row's ID.
        """
        columns = [
            'session_id', 'age', 'gender', 'height', 'weight', 'bmi',
            'systolic_bp', 'diastolic_bp', 'cholesterol', 'blood_sugar',
            'heart_rate', 'smoking_status', 'alcohol_consumption',
            'exercise_hours', 'diet_quality', 'sleep_hours', 'stress_level',
            'family_heart_disease', 'family_cancer', 'family_diabetes',
            'existing_conditions', 'predicted_lifespan', 'health_score',
            'risk_level', 'risk_factors', 'recommendations'
        ]

        values = []
        for col in columns:
            val = data.get(col)
            # Serialize JSON fields
            if col in ('risk_factors', 'recommendations') and val is not None:
                val = json.dumps(val) if not isinstance(val, str) else val
            # Convert booleans for SQLite compatibility
            if col in ('family_heart_disease', 'family_cancer', 'family_diabetes'):
                val = 1 if val else 0
            values.append(val)

        if self.connection_type == 'mysql':
            placeholders = ', '.join(['%s'] * len(columns))
        else:
            placeholders = ', '.join(['?'] * len(columns))

        col_names = ', '.join(columns)
        query = f'INSERT INTO predictions ({col_names}) VALUES ({placeholders})'

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, values)
            conn.commit()
            record_id = cursor.lastrowid
            cursor.close()
            return record_id
        except Exception as e:
            conn.rollback()
            raise RuntimeError(f"Failed to save prediction: {e}")
        finally:
            conn.close()

    def get_predictions(self, session_id: str) -> list:
        """
        Get all predictions for a session, ordered by created_at DESC.
        Args:
            session_id: The session identifier.
        Returns:
            List of prediction dicts.
        """
        if self.connection_type == 'mysql':
            query = 'SELECT * FROM predictions WHERE session_id = %s ORDER BY created_at DESC'
        else:
            query = 'SELECT * FROM predictions WHERE session_id = ? ORDER BY created_at DESC'

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, (session_id,))
            rows = cursor.fetchall()
            results = [self._row_to_dict(row, cursor) for row in rows]
            cursor.close()
            return results
        except Exception as e:
            print(f"Error fetching predictions: {e}")
            return []
        finally:
            conn.close()

    def get_prediction(self, prediction_id: int) -> dict:
        """
        Get a single prediction by ID.
        Args:
            prediction_id: The prediction record ID.
        Returns:
            Prediction dict or None if not found.
        """
        if self.connection_type == 'mysql':
            query = 'SELECT * FROM predictions WHERE id = %s'
        else:
            query = 'SELECT * FROM predictions WHERE id = ?'

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, (prediction_id,))
            row = cursor.fetchone()
            if row is None:
                return None
            result = self._row_to_dict(row, cursor)
            cursor.close()
            return result
        except Exception as e:
            print(f"Error fetching prediction {prediction_id}: {e}")
            return None
        finally:
            conn.close()

    def delete_prediction(self, prediction_id: int) -> bool:
        """
        Delete a prediction by ID.
        Args:
            prediction_id: The prediction record ID.
        Returns:
            True if a row was deleted, False otherwise.
        """
        if self.connection_type == 'mysql':
            query = 'DELETE FROM predictions WHERE id = %s'
        else:
            query = 'DELETE FROM predictions WHERE id = ?'

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, (prediction_id,))
            conn.commit()
            deleted = cursor.rowcount > 0
            cursor.close()
            return deleted
        except Exception as e:
            conn.rollback()
            print(f"Error deleting prediction {prediction_id}: {e}")
            return False
        finally:
            conn.close()

    def _row_to_dict(self, row, cursor=None) -> dict:
        """
        Convert a database row to a dictionary.
        Handles both MySQL and SQLite row formats.
        Parses JSON fields (risk_factors, recommendations).
        """
        if self.connection_type == 'mysql':
            # MySQL: cursor.description has column names
            if cursor and cursor.description:
                columns = [desc[0] for desc in cursor.description]
                result = dict(zip(columns, row))
            else:
                return {}
        else:
            # SQLite: row_factory=sqlite3.Row makes rows dict-like
            result = dict(row)

        # Parse JSON fields
        for json_field in ('risk_factors', 'recommendations'):
            if json_field in result and result[json_field] is not None:
                if isinstance(result[json_field], str):
                    try:
                        result[json_field] = json.loads(result[json_field])
                    except (json.JSONDecodeError, TypeError):
                        pass  # Keep as-is if parsing fails

        # Convert datetime objects to ISO format strings for JSON serialization
        if 'created_at' in result and isinstance(result['created_at'], datetime):
            result['created_at'] = result['created_at'].isoformat()

        # Convert boolean-like integers back to booleans
        for bool_field in ('family_heart_disease', 'family_cancer', 'family_diabetes'):
            if bool_field in result and result[bool_field] is not None:
                result[bool_field] = bool(result[bool_field])

        return result
