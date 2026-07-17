"""
Retrieval examples and query patterns for semantic surveillance memory.
"""

def get_retrieval_examples():
    """Get example retrieval queries and their expected use cases."""
    
    examples = {
        "similar_suspicious_activity": {
            "query": "person loitering near entrance suspicious behavior",
            "description": "Find similar suspicious loitering activities",
            "use_case": "Pattern recognition for repeated suspicious behavior"
        },
        
        "recent_high_risk": {
            "query": "high risk critical threat security breach",
            "description": "Retrieve recent high-risk events",
            "use_case": "Security incident analysis and response"
        },
        
        "repeated_loitering": {
            "query": "loitering prolonged presence suspicious activity",
            "description": "Find repeated loitering incidents",
            "use_case": "Identifying persistent security concerns"
        },
        
        "abandoned_objects": {
            "query": "object abandoned bag backpack suspicious package",
            "description": "Find potential abandoned object scenarios",
            "use_case": "Bomb threat and security alert detection"
        },
        
        "unauthorized_access": {
            "query": "unauthorized access restricted area trespassing",
            "description": "Find unauthorized access attempts",
            "use_case": "Perimeter security and access control"
        },
        
        "crowd_formation": {
            "query": "crowd gathering group formation suspicious assembly",
            "description": "Find unusual crowd formation patterns",
            "use_case": "Public safety and riot prevention"
        }
    }
    
    return examples

def demonstrate_retrieval_patterns(semantic_retriever):
    """Demonstrate various retrieval patterns."""
    
    examples = get_retrieval_examples()
    
    print("=== Semantic Retrieval Examples ===")
    
    for example_name, example_data in examples.items():
        print(f"\n{example_name.upper()}:")
        print(f"Query: {example_data['query']}")
        print(f"Description: {example_data['description']}")
        print(f"Use Case: {example_data['use_case']}")
        
        # Perform the search
        results = semantic_retriever.semantic_search(
            query=example_data['query'],
            top_k=3,
            threshold=0.3
        )
        
        print(f"Results Found: {len(results)}")
        for i, result in enumerate(results[:2]):  # Show top 2
            print(f"  {i+1}. Similarity: {result['similarity']:.3f}")
            print(f"     Event Type: {result['metadata'].get('event_type', 'unknown')}")
            print(f"     Timestamp: {result['timestamp']}")
    
    print("\n=== Specialized Retrieval Methods ===")
    
    # Test specialized methods
    print("\n1. Recent High-Risk Events:")
    high_risk = semantic_retriever.retrieve_recent_high_risk_events(hours=24, top_k=5)
    print(f"Found {len(high_risk)} high-risk events in last 24 hours")
    
    print("\n2. Repeated Loitering Incidents:")
    loitering = semantic_retriever.find_repeated_loitering_incidents(top_k=5)
    print(f"Found {len(loitering)} loitering incidents")
    
    print("\n3. Risk-Level Filtering:")
    critical_events = semantic_retriever.retrieve_by_risk_level("critical", hours=24, top_k=3)
    print(f"Found {len(critical_events)} critical risk events")

# TODO: Add natural language query examples
# TODO: Add cross-camera retrieval examples
# TODO: Add temporal pattern retrieval examples
# TODO: Add semantic clustering examples
# TODO: Add anomaly detection examples
