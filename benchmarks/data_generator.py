import os
import sys
import uuid
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from faker import Faker
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

# Missing dependency warning
try:
    import faker_commerce
    from tqdm import tqdm
except ImportError:
    print("Please install requirements: pip install faker faker-commerce psycopg2-binary pandas numpy python-dotenv tqdm")
    sys.exit(1)

# Load environment variables
backend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'backend')
load_dotenv(os.path.join(backend_dir, '.env'))
DB_URL = os.getenv("SUPABASE_DB_URL")

fake = Faker()
fake.add_provider(faker_commerce.Provider)

# Configuration
NUM_PRODUCTS = 500
NUM_ORDERS = 25000
START_DATE = datetime.now() - timedelta(days=365)
END_DATE = datetime.now()

CATEGORIES = ['Electronics', 'Apparel', 'Home', 'Beauty']
STATUSES = ['completed', 'returned', 'cancelled']
STATUS_WEIGHTS = [0.85, 0.10, 0.05]

# Using a seeded RNG to satisfy the linter
rng = np.random.default_rng(seed=42)

def get_db_connection():
    return psycopg2.connect(DB_URL)

def create_tables(cur):
    """Create the necessary tables if they don't exist."""
    print("Creating tables with constraints and indexes...")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id UUID PRIMARY KEY,
            name VARCHAR(255),
            category VARCHAR(50),
            base_price DECIMAL(10, 2) CHECK (base_price > 0),
            cost_price DECIMAL(10, 2) CHECK (cost_price > 0),
            current_stock INT DEFAULT 0,
            created_at TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS orders (
            id UUID PRIMARY KEY,
            customer_id UUID,
            status VARCHAR(50),
            total_amount DECIMAL(10, 2) CHECK (total_amount >= 0),
            created_at TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS order_items (
            id UUID PRIMARY KEY,
            order_id UUID REFERENCES orders(id),
            product_id UUID REFERENCES products(id),
            quantity INT CHECK (quantity > 0),
            unit_price_at_purchase DECIMAL(10, 2) CHECK (unit_price_at_purchase >= 0)
        );
        
        CREATE TABLE IF NOT EXISTS inventory_logs (
            id UUID PRIMARY KEY,
            product_id UUID REFERENCES products(id),
            change_amount INT,
            reason VARCHAR(50),
            created_at TIMESTAMP
        );
        
        -- Indexes for AI Agent Performance
        CREATE INDEX IF NOT EXISTS idx_order_items_order_id ON order_items(order_id);
        CREATE INDEX IF NOT EXISTS idx_order_items_product_id ON order_items(product_id);
        CREATE INDEX IF NOT EXISTS idx_inventory_logs_product_id ON inventory_logs(product_id);
        CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);
    """)

def generate_products():
    print(f"Generating {NUM_PRODUCTS} products...")
    products = []
    logs = []
    stock_tracking = {}
    
    for _ in range(NUM_PRODUCTS):
        base_price = round(random.uniform(10.0, 1000.0), 2)
        cost_price = round(base_price * random.uniform(0.4, 0.8), 2)
        created_at = START_DATE - timedelta(days=random.randint(1, 30))
        p_id = str(uuid.uuid4())
        
        products.append({
            'id': p_id,
            'name': fake.ecommerce_name(),
            'category': random.choice(CATEGORIES),
            'base_price': base_price,
            'cost_price': cost_price,
            'current_stock': 0, 
            'created_at': created_at
        })
        
        # Initial Stock Restock Log
        initial_stock = random.randint(100, 500)
        logs.append({
            'id': str(uuid.uuid4()),
            'product_id': p_id,
            'change_amount': initial_stock,
            'reason': 'initial_stock',
            'created_at': created_at + timedelta(minutes=5)
        })
        
        stock_tracking[p_id] = {
            'initial': initial_stock,
            'current': initial_stock,
            'created_at': created_at
        }
        
    return pd.DataFrame(products), stock_tracking, logs

def generate_dates(num_dates):
    """Generate dates with 3x seasonality in Nov and Dec."""
    dates = []
    days_in_year = (END_DATE - START_DATE).days
    
    probs = []
    for i in range(days_in_year):
        d = START_DATE + timedelta(days=i)
        probs.append(3.0 if d.month in [11, 12] else 1.0)
            
    probs = np.array(probs) / sum(probs)
    chosen_days = rng.choice(range(days_in_year), size=num_dates, p=probs)
    
    for day_offset in chosen_days:
        time_offset = timedelta(hours=random.randint(0, 23), minutes=random.randint(0, 59))
        dates.append(START_DATE + timedelta(days=int(day_offset)) + time_offset)
        
    return sorted(dates)

def _process_order_items(num_items, available_product_ids, product_ids, weights, stock_tracking, logs, prod_dict, order_date, order_id, status):
    """Helper function to process items for an order, reducing cognitive complexity."""
    num_items = min(num_items, len(available_product_ids))
    avail_indices = [product_ids.index(p) for p in available_product_ids]
    avail_weights = weights[avail_indices]
    
    if avail_weights.sum() > 0:
        avail_weights /= avail_weights.sum()
    else:
        avail_weights = None
        
    chosen_pids = rng.choice(available_product_ids, size=num_items, p=avail_weights, replace=False)
    
    total_amount = 0
    order_items = []
    
    for p_id in chosen_pids:
        # Reorder point logic (~20% of initial)
        if stock_tracking[p_id]['current'] <= (0.2 * stock_tracking[p_id]['initial']):
            restock_amt = stock_tracking[p_id]['initial']
            logs.append({
                'id': str(uuid.uuid4()),
                'product_id': p_id,
                'change_amount': restock_amt,
                'reason': 'restock',
                'created_at': order_date - timedelta(minutes=1)
            })
            stock_tracking[p_id]['current'] += restock_amt
        
        base_price = prod_dict[p_id]['base_price']
        discount = random.uniform(0.90, 0.95) if random.random() < 0.3 else 1.0
        unit_price = round(base_price * discount, 2)
        quantity = random.randint(1, 4)
        
        if status != 'cancelled':
            stock_tracking[p_id]['current'] -= quantity
            logs.append({
                'id': str(uuid.uuid4()),
                'product_id': p_id,
                'change_amount': -quantity,
                'reason': 'sale',
                'created_at': order_date
            })
        
        total_amount += unit_price * quantity
        order_items.append({
            'id': str(uuid.uuid4()),
            'order_id': order_id,
            'product_id': p_id,
            'quantity': quantity,
            'unit_price_at_purchase': unit_price
        })
        
    return order_items, total_amount

def generate_orders_items_and_inventory(products_df, stock_tracking, logs):
    print(f"Generating {NUM_ORDERS} orders logically across time...")
    order_dates = generate_dates(NUM_ORDERS)
    
    weights = rng.pareto(1.16, NUM_PRODUCTS)
    weights /= weights.sum()
    
    orders = []
    all_order_items = []
    prod_dict = products_df.set_index('id').to_dict('index')
    product_ids = products_df['id'].tolist()
    
    for i in tqdm(range(NUM_ORDERS), desc="Generating Orders"):
        order_id = str(uuid.uuid4())
        customer_id = str(uuid.uuid4())
        order_date = order_dates[i]
        status = rng.choice(STATUSES, p=STATUS_WEIGHTS)
        
        available_product_ids = [p for p in product_ids if stock_tracking[p]['created_at'] <= order_date]
        if not available_product_ids:
            continue
            
        num_items = random.randint(1, 5)
        
        order_items, total_amount = _process_order_items(
            num_items, available_product_ids, product_ids, weights, 
            stock_tracking, logs, prod_dict, order_date, order_id, status
        )
        
        all_order_items.extend(order_items)
        orders.append({
            'id': order_id,
            'customer_id': customer_id,
            'status': status,
            'total_amount': total_amount,
            'created_at': order_date
        })
        
    return pd.DataFrame(orders), pd.DataFrame(all_order_items), pd.DataFrame(logs), stock_tracking

def batch_insert(cur, table_name, df):
    if df.empty:
        return
        
    print(f"Targeting {len(df)} rows for {table_name}...")
    columns = list(df.columns)
    df = df.replace({pd.NA: None, np.nan: None})
    values = [tuple(x) for x in df.to_numpy()]
    columns_str = ','.join(columns)
    insert_query = f"INSERT INTO {table_name} ({columns_str}) VALUES %s"
    
    try:
        execute_values(cur, insert_query, values, page_size=1000)
        print(f"Successfully inserted {len(df)} rows tightly into {table_name}.")
    except Exception as e:
        print(f"Failed inserting batch into {table_name}. Error: {e}")
        raise

def sanitize_dataframes(*dfs):
    """Refactored helper function to standardize numeric types for Postgres"""
    for df in dfs:
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                if col in ['current_stock', 'change_amount', 'quantity']:
                    df[col] = df[col].fillna(0).astype(int)
                df[col] = df[col].apply(lambda x: x.item() if hasattr(x, 'item') else x)

def inject_discrepancy(products_df, final_stock):
    """Refactored helper function for injecting intentional noise"""
    # Intentional Noise: This 10% discrepancy is a FEATURE, not a bug, designed to 
    # strictly test the AI Agent's anomaly detection and self-correction capability.
    discrepancy_products = random.sample(products_df['id'].tolist(), int(NUM_PRODUCTS * 0.10))
    for idx, row in products_df.iterrows():
        p_id = row['id']
        actual_stock = final_stock[p_id]['current']
        if p_id in discrepancy_products:
            actual_stock += random.choice([-15, -5, 10, 20])
        products_df.at[idx, 'current_stock'] = actual_stock

def main():
    if not DB_URL:
        raise ValueError("SUPABASE_DB_URL is not set.")
        
    conn = get_db_connection()
    conn.autocommit = False
    cur = conn.cursor()
    
    try:
        create_tables(cur)
        products_df, stock_tracking, initial_logs = generate_products()
        orders_df, order_items_df, logs_df, final_stock = generate_orders_items_and_inventory(products_df, stock_tracking, initial_logs)
        
        inject_discrepancy(products_df, final_stock)
        sanitize_dataframes(products_df, orders_df, order_items_df, logs_df)
        
        batch_insert(cur, 'products', products_df)
        batch_insert(cur, 'orders', orders_df)
        batch_insert(cur, 'order_items', order_items_df)
        batch_insert(cur, 'inventory_logs', logs_df)
        
        conn.commit()
        print("Data successfully generated and inserted.")
    except Exception as e:
        conn.rollback()
        print(f"Data Generation Aborted: {e}")
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    main()
