CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(20) PRIMARY KEY,
    gender VARCHAR(10) NOT NULL,
    senior_citizen BOOLEAN NOT NULL,
    partner BOOLEAN NOT NULL,
    dependents BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS service_usage (
    usage_id SERIAL PRIMARY KEY,
    customer_id VARCHAR(20) NOT NULL UNIQUE REFERENCES customers(customer_id) ON DELETE CASCADE,
    tenure INTEGER NOT NULL CHECK (tenure >= 0),
    phone_service BOOLEAN NOT NULL,
    multiple_lines VARCHAR(25) NOT NULL,
    internet_service VARCHAR(25) NOT NULL,
    online_security VARCHAR(25) NOT NULL,
    online_backup VARCHAR(25) NOT NULL,
    device_protection VARCHAR(25) NOT NULL,
    tech_support VARCHAR(25) NOT NULL,
    streaming_tv VARCHAR(25) NOT NULL,
    streaming_movies VARCHAR(25) NOT NULL,
    contract VARCHAR(25) NOT NULL,
    paperless_billing BOOLEAN NOT NULL,
    payment_method VARCHAR(40) NOT NULL,
    monthly_charges NUMERIC(10, 2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges NUMERIC(10, 2) CHECK (total_charges >= 0),
    churn BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id SERIAL PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    accuracy NUMERIC(6, 4) NOT NULL,
    precision_score NUMERIC(6, 4) NOT NULL,
    recall_score NUMERIC(6, 4) NOT NULL,
    f1_score NUMERIC(6, 4) NOT NULL,
    training_time_sec NUMERIC(8, 4) NOT NULL,
    train_rows INTEGER NOT NULL,
    test_rows INTEGER NOT NULL,
    trained_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS churn_predictions (
    prediction_id SERIAL PRIMARY KEY,
    customer_id VARCHAR(20) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    run_id INTEGER REFERENCES model_runs(run_id) ON DELETE SET NULL,
    churn_probability NUMERIC(6, 4) NOT NULL CHECK (churn_probability >= 0 AND churn_probability <= 1),
    predicted_churn BOOLEAN NOT NULL,
    risk_level VARCHAR(16) NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High')),
    predicted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_service_usage_churn ON service_usage (churn);
CREATE INDEX IF NOT EXISTS idx_service_usage_contract ON service_usage (contract);
CREATE INDEX IF NOT EXISTS idx_churn_predictions_customer ON churn_predictions (customer_id);
CREATE INDEX IF NOT EXISTS idx_churn_predictions_risk ON churn_predictions (risk_level, churn_probability DESC);
CREATE INDEX IF NOT EXISTS idx_model_runs_trained_at ON model_runs (trained_at DESC);
