"""
test_model.py — Integration tests for the dynamic intent pipeline.
"""

from detector import IntentDetector


TEST_CASES = [
    # (input,                              expected_action, expected_intent_contains)
    ("write a code of prime no in python", "generate",     "python"),
    ("book macbook for me",                "purchase",     "macbook"),
    ("good bye",                           "exit",         "exit"),
    ("buy a laptop for me",                "purchase",     "laptop"),
    ("play some music",                    "play",         "play"),
    ("how to use docker",                  "explain",      "docker"),
    ("book a flight to Delhi",             "book",         "flight"),
    ("Generate Rust code for binary search","generate",    "rust"),
    ("hi",                                 "greet",        "greet"),
]

def run_tests() -> None:
    print("\nLoading pipeline …")
    detector = IntentDetector()
    detector.build_or_load()
    print("Pipeline ready. Running tests …\n")

    passed = 0
    for text, exp_action, intent_keyword in TEST_CASES:
        res = detector.detect(text)
        ok_action = res["action"] == exp_action
        ok_intent = intent_keyword in res["intent"]
        status = "PASS ✓" if (ok_action and ok_intent) else "FAIL ✗"
        if ok_action and ok_intent:
            passed += 1
        print(f"  {status}  '{text}'")
        print(f"          action={res['action']} intent={res['intent']} conf={int(res['confidence']*100)}%\n")

    print(f"Results: {passed}/{len(TEST_CASES)} passed.")

if __name__ == "__main__":
    run_tests()