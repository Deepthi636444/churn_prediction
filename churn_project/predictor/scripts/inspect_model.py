import joblib
import pprint
from pathlib import Path

p = Path(__file__).resolve().parent.parent / 'ml' / 'model_bundle.joblib'
if not p.exists():
    print('model bundle not found at', p)
    raise SystemExit(1)

b = joblib.load(p)
print('feature_importances:')
pp = pprint.PrettyPrinter(indent=2)
pp.pprint(b.get('feature_importances'))
print('\nfeature_stats:')
pp.pprint(b.get('feature_stats'))
