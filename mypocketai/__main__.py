# MyPocketAI - interactive command-line app
#
# Run with:  python -m mypocketai

from mypocketai.classifier import CONFIDENCE_THRESHOLD, classify_with_confidence
from mypocketai.learning import add_correction, corrections, load_corrections


def main():
    load_corrections()
    print(f"MyPocketAI - {len(corrections)} corrections loaded.")
    print("Press Enter on an empty line to quit.")

    while True:
        description = input("\nDescribe a photo or video: ").strip()
        if not description:
            break

        category, confidence = classify_with_confidence(description)
        if confidence >= CONFIDENCE_THRESHOLD:
            print(f"  I think: {category} ({confidence:.0%} sure)")
            prompt = "  Correct category (press Enter if that's right): "
        else:
            print(f"  I'm not sure. Best guess: {category} ({confidence:.0%} sure)")
            prompt = "  Which category is it? (press Enter to skip): "

        answer = input(prompt).strip().lower()
        if answer:
            add_correction(description, answer)
            print(f"  Thanks! I'll remember that this is '{answer}'.")

    print("Goodbye!")


if __name__ == "__main__":
    main()
