from decimal import Decimal
from datetime import datetime, date


def convert_decimal(obj):
    if isinstance(obj, Decimal):
        return float(obj)
    elif isinstance(obj, (float, int)):
        return obj
    elif isinstance(obj, datetime):
        return obj.strftime('%Y-%m-%d')
    elif obj is None:
        return ""
    return str(obj)


def safe_len(value):
    
    try:
        return len(str(value))
    except Exception:
        return 0

 
def serialize_value(obj):
    """Serialize Decimal/datetime for JSON."""
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: serialize_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [serialize_value(v) for v in obj]
    return obj
