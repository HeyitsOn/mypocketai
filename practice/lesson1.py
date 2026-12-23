# Lesson 1: rules vs learning

from mypocketai.embeddings import embed
from mypocketai.similarity import cosine_similarity

# --- Part 1: a RULE ---
FOOD_WORDS = {"pasta", "cake", "pizza", "lasagne"}

def is_food_rule(text):
    for word in text.lower().split():
        if word in FOOD_WORDS:                                   # blank 1
            return True
    return False

# --- Part 2: LEARNING ---
def food_score_learned(text):
    return cosine_similarity(embed(text), embed("a plate of food"))   # blank 2

# --- Try both ---
for text in ["Pasta for dinner", "Grandma's lasagne", "Hiking trip", "Spaghetti bolognese"]:
    print(text, "| rule:", is_food_rule(text), "| learned:", round(food_score_learned(text), 2))   # blank 3
