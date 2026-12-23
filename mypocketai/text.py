# MyPocketAI - shared text preprocessing
#
# Both the classifier and the learning module need to turn a description
# into a list of meaningful words. Keeping that in one place means they
# always agree on what a "word" is.

# Common words that say nothing about what a photo or video shows.
# A set, because the only question we ask is "is this word in here?"
STOP_WORDS = {
    "a", "an", "and", "the", "of", "on", "in", "at", "to", "for", "from",
    "with", "over", "my", "our", "is", "this", "that", "someone",
    "photo", "picture", "video",
}

PUNCTUATION = ".,!?;:'\""


def tokenize(text):
    """Split text into lowercase words, without punctuation or stop words."""
    words = []
    for word in text.lower().split():
        word = word.strip(PUNCTUATION)
        if word and word not in STOP_WORDS:
            words.append(word)
    return words
