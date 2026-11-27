
import subprocess
import sys

commands = [
    (
        "NEET Evaluation",
        [sys.executable, "-m", "neet_assistant.evaluation.run_neet_evaluation"]
    ),
    (
        "Hirrx Evaluation",
        [sys.executable, "-m", "hirrx_match.evaluation.run_evaluation"]
    ),
    (
        "Automated Tests",
        [sys.executable, "-m", "pytest", "-q"]
    ),
]

print("================================")
print("     PRIVATE LLM PLATFORM")
print("================================")

for name, command in commands:
    print(f"\nRunning: {name}")
    print("-" * 45)

    result = subprocess.run(command)

    if result.returncode != 0:
        print(f"\nFAILED: {name}")
        sys.exit(result.returncode)

    print(f"\nPASSED: {name}")

print("\n================================")
print(" ALL EVALUATIONS AND TESTS PASSED")
print("================================")
