
from src.rag import build_index


def detect_conflicts():

    chunks, embeddings = build_index()

    findings = []

    for chunk in chunks:
        text = chunk["text"].lower()
        source = chunk["source"]

        # Detect orientation timing differences
        if "10:00 am" in text and "orientation" in text:
            findings.append({
                "source": source,
                "issue": "HR orientation scheduled at 10:00 AM"
            })

        if "9:30 am" in text and "welcome session" in text:
            findings.append({
                "source": source,
                "issue": "Welcome session scheduled at 9:30 AM"
            })

    # Check for conflicting schedules
    has_orientation = any(
        "10:00 AM" in item["issue"]
        for item in findings
    )

    has_welcome = any(
        "9:30 AM" in item["issue"]
        for item in findings
    )

    if has_orientation and has_welcome:

        return {
            "conflict_detected": True,
            "status": "Human clarification required",
            "message": (
                "Two onboarding sessions have different timings. "
                "The HR orientation is at 10:00 AM, while the "
                "welcome session is at 9:30 AM. It is unclear "
                "whether these are separate sessions. "
                "Human clarification is required."
            ),
            "evidence": findings
        }

    return {
        "conflict_detected": False,
        "status": "No timing conflict detected",
        "message": "No conflicting session timings were detected.",
        "evidence": findings
    }


if __name__ == "__main__":
    result = detect_conflicts()

    print("\n===== CONFLICT DETECTION =====\n")
    print(result)
