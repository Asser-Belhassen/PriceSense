import requests
import json

r = requests.post('http://localhost:8000/api/search', data={'query': 'laptop'})
data = r.json()
recs = data.get('recommendations', [])
print(f'Status: {r.status_code}, Recommendations: {len(recs)}')
for rec in recs[:3]:
    expl = rec.get('explanation', {})
    text = expl.get('text', '')[:100]
    trust = expl.get('trust', 0)
    etype = expl.get('type', 'unknown')
    print(f"  [{etype}] Trust: {trust:.2f} | {text}")
