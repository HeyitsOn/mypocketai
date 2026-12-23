# MyPocketAI - interactive command-line app
#
# Run with:  python -m mypocketai

from mypocketai.embeddings import get_model
from mypocketai.learning import add_correction, corrections, load_corrections
from mypocketai.semantic import classify_semantic


def main():
    load_corrections()
    print("Loading the AI model (this takes a few seconds)...")
    get_model()
    print(f"MyPocketAI - {len(corrections)} corrections loaded.")
    print("Press Enter on an empty line to quit.")

    while True:
        description = input("\nDescribe a photo or video: ").strip()
        if not description:
            break

        result = classify_semantic(description)
        if result.is_sure:
            print(f"  I think: {result.category}  (closest to {result.closest_example!r})")
            prompt = "  Correct category (press Enter if that's right): "
        elif result.category == "uncategorised":
            print("  I don't recognise this yet.")
            prompt = "  Which category is it? (press Enter to skip): "
        else:
            print(f"  I'm not sure: it could be {result.category} or {result.runner_up}.")
            prompt = "  Which category is it? (press Enter to skip): "

        answer = input(prompt).strip().lower()
        if answer:
            add_correction(description, answer)
            print(f"  Thanks! I'll remember that this is '{answer}'.")

    print("Goodbye!")


if __name__ == "__main__":
    main()
