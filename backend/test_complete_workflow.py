import requests
import json
import time

def test_workflow():
    url = "http://localhost:8000/api/search"
    query = "performance laptop for gaming"
    
    print(f"\n🚀 Testing Search Workflow: Query='{query}'")
    print("-" * 50)
    
    # User Profile (Triggering all agents)
    user_profile = {
        "user_id": "test_user_001",
        "monthly_income": 6000,
        "credit_score": 750,
        "monthly_expenses": 2500,
        "savings": 15000,
        "current_debt": 500
    }
    
    # Form-data format as required by the API
    data = {
        "query": query,
        "user_profile": json.dumps(user_profile),
        "max_results": 5
    }
    
    start_time = time.time()
    try:
        response = requests.post(url, data=data)
        elapsed = (time.time() - start_time) * 1000
        
        if response.status_code == 200:
            result = response.json()
            recs = result.get('recommendations', [])
            meta = result.get('metadata', {})
            
            print(f"✅ Status: 200 OK")
            print(f"⏱️ Total Time: {elapsed:.2f}ms")
            print(f"🔍 Recommendations Found: {len(recs)}")
            print(f"📊 Metadata: Candidates={meta.get('total_candidates', 0)}, Affordable={meta.get('affordable_count', 0)}")
            
            print("\n📈 Agent Timings (Confirming Workflow Steps):")
            timings = meta.get('agent_timings', {})
            for agent, t in timings.items():
                print(f"  • {agent.capitalize()}: {t}ms")
                
            print("\n🏆 Top Results:")
            for i, rec in enumerate(recs[:3], 1):
                prod = rec.get('product', {})
                score = rec.get('final_score', 0)
                expl = rec.get('explanation', {}).get('text', 'No explanation')
                print(f"  {i}. {prod.get('name')} - Score: {score:.2f}")
                print(f"     Price: ${prod.get('price')} | {expl[:100]}...")
            
            print("-" * 50)
            print("✅ Workflow test COMPLETE.")
        else:
            print(f"❌ Error {response.status_code}: {response.text}")
            
    except Exception as e:
        print(f"❌ Connection failed: {str(e)}")

if __name__ == "__main__":
    test_workflow()
