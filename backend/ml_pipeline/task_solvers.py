"""
Task-specific algorithmic solvers for the Nemotron reasoning benchmark.
These serve two purposes:
  1. Verify model outputs against ground truth programmatically
  2. Generate synthetic training data with verified correct answers

Covers all 6 identified task types from the competition dataset.
"""
import re
import math
from typing import Optional, List, Tuple, Dict


# ══════════════════════════════════════════════════════════════════════
# 1. NUMERAL CONVERSION (Decimal ↔ Roman)
# ══════════════════════════════════════════════════════════════════════

ROMAN_VALUES = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
    (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]

def int_to_roman(num: int) -> str:
    """Convert an integer to a Roman numeral string."""
    result = []
    for value, numeral in ROMAN_VALUES:
        while num >= value:
            result.append(numeral)
            num -= value
    return "".join(result)


def roman_to_int(s: str) -> int:
    """Convert a Roman numeral string to an integer."""
    roman_map = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(s.upper()):
        val = roman_map.get(ch, 0)
        if val < prev:
            total -= val
        else:
            total += val
        prev = val
    return total


def solve_numeral_conversion(prompt: str) -> Optional[str]:
    """
    Solve numeral conversion tasks.
    Detects the target number and converts to Roman numerals.
    """
    match = re.search(r'write the number\s+(\d+)\s+in', prompt, re.IGNORECASE)
    if match:
        num = int(match.group(1))
        return int_to_roman(num)
    return None


# ══════════════════════════════════════════════════════════════════════
# 2. UNIT CONVERSION (Linear scaling factor)
# ══════════════════════════════════════════════════════════════════════

def solve_unit_conversion(prompt: str) -> Optional[str]:
    """
    Solve unit conversion tasks by deriving the linear scaling factor
    from the provided examples and applying to the target.
    """
    # Extract example pairs: "X m becomes Y"
    examples = re.findall(r'([\d.]+)\s*m\s+becomes\s+([\d.]+)', prompt)
    if not examples:
        return None

    # Compute average conversion factor
    ratios = []
    for input_val, output_val in examples:
        inp = float(input_val)
        out = float(output_val)
        if inp > 0:
            ratios.append(out / inp)

    if not ratios:
        return None

    avg_ratio = sum(ratios) / len(ratios)

    # Extract target measurement
    target_match = re.search(r'convert the following measurement:\s*([\d.]+)\s*m', prompt, re.IGNORECASE)
    if not target_match:
        return None

    target = float(target_match.group(1))
    result = target * avg_ratio

    return f"{result:.2f}"


# ══════════════════════════════════════════════════════════════════════
# 3. GRAVITY (Modified gravitational constant d = 0.5*g*t^2)
# ══════════════════════════════════════════════════════════════════════

def solve_gravity(prompt: str) -> Optional[str]:
    """
    Solve modified gravity tasks.
    Derives g from examples, then computes d for the target t.
    """
    # Extract example observations: "t = Xs, distance = Ym"
    examples = re.findall(r't\s*=\s*([\d.]+)s.*?distance\s*=\s*([\d.]+)\s*m', prompt)
    if not examples:
        return None

    # Derive g from each example: g = 2*d / t^2
    g_values = []
    for t_str, d_str in examples:
        t = float(t_str)
        d = float(d_str)
        if t > 0:
            g = (2 * d) / (t * t)
            g_values.append(g)

    if not g_values:
        return None

    avg_g = sum(g_values) / len(g_values)

    # Extract target time
    target_match = re.search(r'falling distance for t\s*=\s*([\d.]+)s', prompt, re.IGNORECASE)
    if not target_match:
        return None

    target_t = float(target_match.group(1))
    result = 0.5 * avg_g * target_t * target_t

    return f"{result:.2f}"


# ══════════════════════════════════════════════════════════════════════
# 4. ENCRYPTION / SUBSTITUTION CIPHER
# ══════════════════════════════════════════════════════════════════════

def solve_encryption(prompt: str) -> Optional[str]:
    """
    Solve substitution cipher tasks.
    Builds a character mapping from example pairs and decrypts the target.
    """
    # Extract example pairs: "encrypted -> decrypted"
    example_lines = re.findall(r'(.+?)\s*->\s*(.+)', prompt)
    if not example_lines:
        return None

    # Build character mapping from examples
    char_map = {}
    for encrypted, decrypted in example_lines:
        enc_words = encrypted.strip().split()
        dec_words = decrypted.strip().split()
        if len(enc_words) == len(dec_words):
            for ew, dw in zip(enc_words, dec_words):
                if len(ew) == len(dw):
                    for ec, dc in zip(ew, dw):
                        if ec.isalpha() and dc.isalpha():
                            char_map[ec.lower()] = dc.lower()

    # Extract target text to decrypt
    target_match = re.search(r'decrypt the following text:\s*(.+?)$', prompt, re.IGNORECASE | re.MULTILINE)
    if not target_match:
        return None

    target = target_match.group(1).strip().strip('"')

    # Decrypt
    result = []
    for ch in target:
        if ch.lower() in char_map:
            mapped = char_map[ch.lower()]
            result.append(mapped.upper() if ch.isupper() else mapped)
        else:
            result.append(ch)

    return "".join(result)


# ══════════════════════════════════════════════════════════════════════
# 5. BIT MANIPULATION
# ══════════════════════════════════════════════════════════════════════

def solve_bit_manipulation(prompt: str) -> Optional[str]:
    """
    Attempt to solve bit manipulation tasks.
    Tries common transforms: NOT, rotate, XOR with constant, reverse, etc.
    This is a heuristic approach — some patterns may be too complex.
    """
    # Extract example pairs
    examples = re.findall(r'([01]{8})\s*->\s*([01]{8})', prompt)
    if len(examples) < 3:
        return None

    # Extract target
    target_match = re.search(r'output for:\s*([01]{8})', prompt)
    if not target_match:
        return None

    target = target_match.group(1)

    # Try common single operations
    transforms = [
        ("NOT", lambda b: ''.join('1' if c == '0' else '0' for c in b)),
        ("REVERSE", lambda b: b[::-1]),
        ("ROT_LEFT_1", lambda b: b[1:] + b[0]),
        ("ROT_LEFT_2", lambda b: b[2:] + b[:2]),
        ("ROT_LEFT_3", lambda b: b[3:] + b[:3]),
        ("ROT_RIGHT_1", lambda b: b[-1] + b[:-1]),
        ("ROT_RIGHT_2", lambda b: b[-2:] + b[:-2]),
        ("ROT_RIGHT_3", lambda b: b[-3:] + b[:-3]),
        ("SWAP_HALVES", lambda b: b[4:] + b[:4]),
        ("SHIFT_LEFT_1", lambda b: b[1:] + '0'),
        ("SHIFT_RIGHT_1", lambda b: '0' + b[:-1]),
    ]

    # Try XOR with various constants derived from examples
    for xor_val in range(256):
        xor_bits = format(xor_val, '08b')

        def xor_transform(b, xv=xor_bits):
            return ''.join(str(int(a) ^ int(c)) for a, c in zip(b, xv))

        if all(xor_transform(inp) == out for inp, out in examples):
            return xor_transform(target)

    # Try simple transforms
    for name, func in transforms:
        if all(func(inp) == out for inp, out in examples):
            return func(target)

    # Try compound: NOT + rotate, rotate + XOR, etc.
    for _, func1 in transforms:
        for _, func2 in transforms:
            compound = lambda b, f1=func1, f2=func2: f2(f1(b))
            if all(compound(inp) == out for inp, out in examples):
                return compound(target)

    return None  # Pattern too complex for heuristic solver


# ══════════════════════════════════════════════════════════════════════
# 6. EQUATION TRANSFORMATION
# ══════════════════════════════════════════════════════════════════════

def solve_equation_transform(prompt: str) -> Optional[str]:
    """
    Attempt to solve equation transformation tasks.
    These involve symbolic substitution rules on special characters.
    Very hard to solve algorithmically — returns None for complex patterns.
    """
    # Extract examples
    examples = re.findall(r'(.+?)\s*=\s*(.+)', prompt)
    if len(examples) < 2:
        return None

    # Extract target
    target_match = re.search(r'result for:\s*(.+?)$', prompt, re.MULTILINE)
    if not target_match:
        return None

    # These are typically character-level transformations
    # Very difficult to solve programmatically without more context
    # Return None to let the model handle these
    return None


# ══════════════════════════════════════════════════════════════════════
# UNIFIED SOLVER
# ══════════════════════════════════════════════════════════════════════

def solve_task(prompt: str) -> Tuple[Optional[str], str]:
    """
    Attempt to solve a task using algorithmic solvers.
    Returns (answer, task_type) or (None, task_type) if unsolvable.
    """
    from backend.ml_pipeline.data_prep import classify_task

    task_type = classify_task(prompt)

    solvers = {
        "numeral_conversion": solve_numeral_conversion,
        "unit_conversion": solve_unit_conversion,
        "gravity": solve_gravity,
        "encryption": solve_encryption,
        "bit_manipulation": solve_bit_manipulation,
        "equation_transform": solve_equation_transform,
    }

    solver = solvers.get(task_type)
    if solver:
        answer = solver(prompt)
        return answer, task_type

    return None, task_type


def batch_solve(prompts: List[str]) -> List[Dict]:
    """
    Attempt to solve a batch of prompts algorithmically.
    Returns solve rate and results per task type.
    """
    results = []
    solved_count = 0

    for prompt in prompts:
        answer, task_type = solve_task(prompt)
        if answer is not None:
            solved_count += 1
        results.append({
            "task_type": task_type,
            "solved": answer is not None,
            "answer": answer,
        })

    print(f"[Solver] Solved {solved_count}/{len(prompts)} ({100*solved_count/len(prompts):.1f}%)")
    return results


def generate_verified_training_data(
    num_samples: int = 5000,
) -> List[Dict]:
    """
    Generate synthetic training data with algorithmically verified answers.
    Useful for bootstrapping training data where the solver can handle the task.
    """
    import random

    samples = []

    # Generate numeral conversion samples
    for _ in range(num_samples // 4):
        num = random.randint(1, 3999)
        roman = int_to_roman(num)
        # Create varied prompt formats
        example_nums = random.sample(range(1, 100), min(4, random.randint(2, 5)))
        examples_str = "\n".join(f"{n} -> {int_to_roman(n)}" for n in example_nums)
        prompt = (
            f"In Alice's Wonderland, numbers are secretly converted into a different "
            f"numeral system. Some examples are given below:\n{examples_str}\n"
            f"Now, write the number {num} in the Wonderland numeral system."
        )
        samples.append({"prompt": prompt, "answer": roman, "task_type": "numeral_conversion"})

    # Generate unit conversion samples
    for _ in range(num_samples // 4):
        factor = round(random.uniform(0.3, 3.0), 4)
        num_examples = random.randint(3, 5)
        inputs = [round(random.uniform(5, 50), 2) for _ in range(num_examples)]
        examples_str = "\n".join(f"{v} m becomes {round(v * factor, 2)}" for v in inputs)
        target = round(random.uniform(5, 50), 2)
        answer = round(target * factor, 2)
        prompt = (
            f"In Alice's Wonderland, a secret unit conversion is applied to measurements. "
            f"For example:\n{examples_str}\n"
            f"Now, convert the following measurement: {target} m"
        )
        samples.append({"prompt": prompt, "answer": str(answer), "task_type": "unit_conversion"})

    # Generate gravity samples
    for _ in range(num_samples // 4):
        g = round(random.uniform(5, 25), 2)
        num_examples = random.randint(3, 5)
        times = [round(random.uniform(1, 5), 2) for _ in range(num_examples)]
        examples_str = "\n".join(
            f"For t = {t}s, distance = {round(0.5 * g * t * t, 2)} m" for t in times
        )
        target_t = round(random.uniform(1, 5), 2)
        answer = round(0.5 * g * target_t * target_t, 2)
        prompt = (
            f"In Alice's Wonderland, the gravitational constant has been secretly changed. "
            f"Here are some example observations:\n{examples_str}\n"
            f"Now, determine the falling distance for t = {target_t}s given d = 0.5*g*t^2."
        )
        samples.append({"prompt": prompt, "answer": str(answer), "task_type": "gravity"})

    # Generate encryption samples
    for _ in range(num_samples // 4):
        alphabet = list("abcdefghijklmnopqrstuvwxyz")
        shuffled = alphabet.copy()
        random.shuffle(shuffled)
        cipher_map = dict(zip(alphabet, shuffled))
        reverse_map = {v: k for k, v in cipher_map.items()}

        word_bank = [
            "alice", "queen", "king", "dragon", "wizard", "rabbit", "hatter",
            "castle", "forest", "garden", "mirror", "potion", "crystal",
            "treasure", "secret", "book", "door", "puzzle", "story", "map",
            "creates", "chases", "explores", "watches", "dreams", "follows",
            "reads", "sees", "draws", "finds", "the", "in", "near", "under",
        ]

        def encrypt_word(w):
            return "".join(cipher_map.get(c, c) for c in w)

        num_examples = random.randint(3, 5)
        examples = []
        for _ in range(num_examples):
            phrase_len = random.randint(2, 4)
            words = random.sample(word_bank, phrase_len)
            encrypted = " ".join(encrypt_word(w) for w in words)
            decrypted = " ".join(words)
            examples.append(f"{encrypted} -> {decrypted}")

        target_len = random.randint(2, 3)
        target_words = random.sample(word_bank, target_len)
        target_encrypted = " ".join(encrypt_word(w) for w in target_words)
        target_decrypted = " ".join(target_words)

        examples_str = "\n".join(examples)
        prompt = (
            f"In Alice's Wonderland, secret encryption rules are used on text. "
            f"Here are some examples:\n{examples_str}\n"
            f"Now, decrypt the following text: {target_encrypted}"
        )
        samples.append({"prompt": prompt, "answer": target_decrypted, "task_type": "encryption"})

    random.shuffle(samples)
    print(f"[Solver] Generated {len(samples)} verified synthetic samples")
    return samples
