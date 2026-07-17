import sys
import os

# Add the project root to sys.path to allow imports from app.*
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

try:
    from app.services.reasoning.context_builder import ContextBuilder
    from app.services.reasoning.prompt_builder import PromptBuilder
except ImportError as e:
    print(f"Import Error: {e}")
    print("Ensure you are running this script from within the app/services/reasoning directory or the project root.")
    sys.exit(1)

def run_test():
    print("=== Reasoning Chain Test ===\n")

    # 1. Create mock data
    detected_objects = [
        {"type": "person", "confidence": 0.91, "track_id": 1},
        {"type": "bag", "confidence": 0.75, "track_id": 2}
    ]
    tracking_history = [
        {"track_id": 1, "positions": [[100, 200], [110, 205]], "duration_seconds": 45}
    ]
    temporal_events = [
        "Person entered frame at 10:01",
        "Bag placed on ground at 10:02"
    ]
    camera_id = "cam_01"

    print("Step 1: Mock data created.")

    # 2. Build the context
    cb = ContextBuilder()
    context = cb.build_context(
        detected_objects=detected_objects,
        tracking_history=tracking_history,
        temporal_events=temporal_events,
        camera_id=camera_id
    )

    print("\nStep 2: Context built:")
    import json
    print(json.dumps(context, indent=2))

    # 3. Build the prompt
    pb = PromptBuilder()
    prompt = pb.build_prompt(context, "")

    print("\nStep 3: Prompt built:")
    print("-" * 50)
    print(prompt)
    print("-" * 50)

    # 4. Assertions
    print("\nStep 4: Running assertions...")
    
    assert "JSON" in prompt, "Error: Prompt missing 'JSON' requirement"
    assert "risk_level" in prompt, "Error: Prompt missing 'risk_level' field"
    
    print("✓ Assertion 'JSON' requirement present.")
    print("✓ Assertion 'risk_level' field present.")

    print("\n=== All checks passed ===")

if __name__ == "__main__":
    run_test()
