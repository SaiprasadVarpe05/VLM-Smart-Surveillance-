import sys
import os

# Add the project root to sys.path to allow imports from app.*
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

try:
    from app.services.query.query_processor import QueryProcessor
    from app.services.query.response_generator import ResponseGenerator
except ImportError as e:
    print(f"Import Error: {e}")
    print("Ensure you are running this script from within the app/services/query directory or the project root.")
    sys.exit(1)

def test_query_flow():
    print("=== Testing Query → Response Flow ===\n")

    # 1. Initialize services
    qp = QueryProcessor()
    rg = ResponseGenerator()

    # 2. Define test queries
    test_queries = [
        "What happened near the entrance last night?",
        "Is there any high risk activity on cam_01?",
        "Show me all persons detected recently",
        "Give me a summary of threats"
    ]

    # 3. Define mock retrieved events
    mock_events = [
        {"document": "Person loitering near gate for 45 seconds", "metadata": {"camera_id": "cam_01", "risk_level": "high", "timestamp": "1234567890"}},
        {"document": "Unattended bag detected at entrance", "metadata": {"camera_id": "cam_02", "risk_level": "critical", "timestamp": "1234567891"}}
    ]

    print("Mock Events:")
    for i, ev in enumerate(mock_events, 1):
        print(f"  {i}. [{ev['metadata']['camera_id']}] {ev['metadata']['risk_level'].upper()} - {ev['document']}")
    print("\n---\n")

    # 4. Process each query and generate a response
    response_texts = []
    for query in test_queries:
        print(f"Query: \"{query}\"")

        # Process query
        query_result = qp.process_query(query)
        intent = query_result.get("intent", "unknown")
        print(f"  Classified Intent: {intent}")

        # Generate response
        response = rg.generate(query_result, mock_events)
        response_text = response.get("response_text", "")
        response_texts.append(response_text)

        print(f"  Generated Response:")
        print(f"  {response_text.strip()}")
        print("-" * 50)

    # 5. Assertions
    print("\nRunning assertions...")
    for i, txt in enumerate(response_texts, 1):
        assert txt.strip(), f"Response {i} is empty!"
    print("✓ All response_texts are non-empty")

    print("\n=== All query flow checks passed ===")

if __name__ == "__main__":
    test_query_flow()
