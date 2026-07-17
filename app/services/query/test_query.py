from app.services.query.query_processor import QueryProcessor

def test_query_processor():
    processor = QueryProcessor()
    
    test_cases = [
        ("What happened near the entrance?", "location_activity"),
        ("Show me the latest risk summary", "risk_summary"),
        ("Who is that person?", "find_entity"),
        ("What were the last events?", "recent_events"),
        ("Hello there", "unknown")
    ]
    
    print("=== Testing QueryProcessor ===")
    for query, expected in test_cases:
        result = processor.process_query(query)
        intent = result["intent"]
        status = "PASS" if intent == expected else f"FAIL (Expected {expected}, got {intent})"
        print(f"Query: '{query}' -> Intent: {intent} [{status}]")
    print("=== Test Complete ===")

if __name__ == "__main__":
    test_query_processor()
