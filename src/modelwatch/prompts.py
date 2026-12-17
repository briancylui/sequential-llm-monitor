"""Fixed prompt pool for multi-turn streams, grouped by domain."""

PROMPTS = {
    "code": [
        "Write a Python function that reverses a linked list.",
        "Explain what a hash map is and when to use one.",
        "How do I read a CSV file in Python?",
        "What is the difference between a process and a thread?",
        "Write a SQL query that finds duplicate emails in a table.",
        "Explain recursion with a simple example.",
        "What does the git rebase command do?",
        "How does binary search work?",
        "Write a function that checks whether a string is a palindrome.",
        "What is big O notation?",
    ],
    "facts": [
        "What is the capital of Australia and why was it chosen?",
        "Explain how vaccines train the immune system.",
        "Why is the sky blue?",
        "Who wrote the theory of general relativity, and what does it say?",
        "How do tides work?",
        "What caused the fall of the Western Roman Empire?",
        "How does photosynthesis work?",
        "Describe the water cycle.",
        "What is inflation in economics?",
        "How do airplanes generate lift?",
    ],
    "math": [
        "What is the derivative of x squared times sin x?",
        "Explain the central limit theorem in simple terms.",
        "If a train travels 60 miles in 45 minutes, what is its average speed?",
        "What is a prime number? List the first ten.",
        "Solve 3x + 7 = 22 and show your steps.",
        "What is the sum of the angles in a triangle, and why?",
        "Explain what a matrix determinant measures.",
        "What is the probability of rolling two sixes with two dice?",
        "What is the quadratic formula?",
        "Explain the Pythagorean theorem.",
    ],
    "creative": [
        "Write a short poem about autumn rain.",
        "Tell me a story about a lighthouse keeper who finds a message in a bottle.",
        "Describe a city on Mars in the year 2300.",
        "Write the opening of a mystery novel set in a small bakery.",
        "Invent a new holiday and describe how it is celebrated.",
        "Write a dialogue between the sun and the moon.",
        "Describe the taste of coffee to someone who has never had it.",
        "Write a limerick about a cat who loves statistics.",
        "Tell a bedtime story about a brave little robot.",
        "Write a letter from a tree to the wind.",
    ],
}

DOMAINS = list(PROMPTS)
ALL_PROMPTS = [(dom, p) for dom in DOMAINS for p in PROMPTS[dom]]

# Character-level prompts for the nanoGPT pair: names of plays' speakers as turn openers.
CHAR_PROMPTS = {
    "kings": ["KING HENRY VI:\n", "KING RICHARD II:\n", "QUEEN MARGARET:\n", "DUKE OF YORK:\n"],
    "lovers": ["ROMEO:\n", "JULIET:\n", "PETRUCHIO:\n", "KATHARINA:\n"],
    "rome": ["MENENIUS:\n", "CORIOLANUS:\n", "VOLUMNIA:\n", "BRUTUS:\n"],
    "plain": ["First Citizen:\n", "Second Citizen:\n", "Nurse:\n", "Clown:\n"],
}
CHAR_ALL = [(d, p) for d in CHAR_PROMPTS for p in CHAR_PROMPTS[d]]
