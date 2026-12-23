# MyPocketAI - interactive command-line app
#
# Run with:  python -m mypocketai

from mypocketai.classifier import classify
from mypocketai.learning import add_correction, corrections, load_corrections


def main():
    load_corrections()
    print(f"MyPocketAI - {len(corrections)} corrections loaded.")
    print("Press Enter on an empty line to quit.")

    while True:
        description = input("\nDescribe a photo or video: ").strip()
        if not description:
            break

        print(f"  I think: {classify(description)}")
        answer = input("  Correct category (press Enter if that's right): ").strip().lower()
        if answer:
            add_correction(description, answer)
            print(f"  Thanks! I'll remember that this is '{answer}'.")

    print("Goodbye!")


if __name__ == "__main__":
    main()
