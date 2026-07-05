import requests, json

resp = requests.post('http://localhost:8000/api/search', data={'query': 'laptop'})
if resp.status_code == 200:
    data = resp.json()
    print(json.dumps(data, indent=2))
else:
    print(f"Error {resp.status_code}: {resp.text}")
