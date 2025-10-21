import os
import pandas as pd
import numpy as np
import re
import lightgbm as lgb
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")

# ==========================
# 1️⃣ Load Models
# ==========================
# LightGBM model
model = lgb.Booster(model_file="lgbm_price_model.txt")

# Text embedding model
text_model = SentenceTransformer("all-MiniLM-L6-v2")

# Unit mapping and label encoder
unit_mapping = {
    "ounce": "weight_g", "oz": "weight_g", "oounce": "weight_g",
    "pound": "weight_g", "lb": "weight_g", "gram": "weight_g",
    "fl oz": "volume_ml", "fluid ounce": "volume_ml", "fl": "volume_ml",
    "count": "count", "ct": "count", "none": "count"
}

le = LabelEncoder()
le.fit(["weight", "volume", "count"])

def parse_fields(text):
    item_name = re.search(r"Item Name:\s*(.*?)(?:,|\n|$)", text, re.I)
    value = re.search(r"Value:\s*([\d.]+)", text, re.I)
    unit = re.search(r"Unit:\s*([A-Za-z ]+)", text, re.I)
    pack = re.search(r"Pack of (\d+)", text, re.I)
    bullets = re.findall(r"Bullet Point \d+:\s*(.*)", text, re.I)
    return {
        'item_name': item_name.group(1).strip() if item_name else "",
        'value': float(value.group(1)) if value else None,
        'unit': unit.group(1).strip() if unit else "",
        'pack_quantity': int(pack.group(1)) if pack else 1,
        'bullet_points': " | ".join(bullets)
    }

def normalize_value(val, unit_clean):
    if pd.isna(val) or val == 0:
        return 1
    unit_clean = str(unit_clean).lower()
    if unit_clean in ["ounce", "oz"]:
        return val * 28.35
    elif unit_clean in ["pound", "lb"]:
        return val * 453.592
    elif unit_clean in ["gram"]:
        return val
    elif unit_clean in ["fl oz", "fluid ounce", "fl"]:
        return val * 29.57
    else:
        return val

def get_unit_type(unit_std):
    if unit_std == "weight_g":
        return "weight"
    elif unit_std == "volume_ml":
        return "volume"
    else:
        return "count"


def predictor(sample_id, catalog_content, image_link=None):
    fields = parse_fields(catalog_content)
    unit_clean = fields["unit"].strip().lower() if fields["unit"] else "none"
    unit_std = unit_mapping.get(unit_clean, "count")
    value_norm = normalize_value(fields["value"], unit_clean)
    unit_type = get_unit_type(unit_std)
    unit_type_enc = le.transform([unit_type])[0]
    pack_quantity = fields["pack_quantity"] if fields["pack_quantity"] > 0 else 1
    text_full = " ".join([fields["item_name"], fields["bullet_points"], catalog_content])
    emb = text_model.encode([text_full], convert_to_numpy=True)
    X_row = np.hstack([[value_norm, unit_type_enc, pack_quantity], emb[0]]).reshape(1, -1)
    price = model.predict(X_row, num_iteration=model.best_iteration)[0]
    return price

if __name__ == "__main__":
    DATASET_FOLDER = 'dataset/'
    
    # Read test data
    test = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'))
    
    # Apply predictor function to each row
    test['price'] = test.apply(
        lambda row: predictor(row['sample_id'], row['catalog_content'], row.get('image_link', None)), 
        axis=1
    )
    
    # Select only required columns for output
    output_df = test[['sample_id', 'price']]
    
    # Save predictions
    output_filename = os.path.join(DATASET_FOLDER, 'test_out.csv')
    output_df.to_csv(output_filename, index=False)
    
    print(f"✅ Predictions saved to {output_filename}")
    print(f"Total predictions: {len(output_df)}")
    print(f"Sample predictions:\n{output_df.head()}")
