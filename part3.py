"""
Goal: Highest-probability parse using a PCFG, with POS tags (from your BiLSTM)
      as the terminal layer.

Inputs:
  - cfg / counts / probs: representations of your PCFG
  - true POS tags or POS tags as the output of a trained BiLSTM POS tagger

Output:
  - For each sentence line from stdin or a file, print one bracketed tree to stdout
    (or an empty line if no parse) with its probability.

Keep these three phases conceptually separate:
  (1) POS tagging + diagonal initialization
  (2) CKY dynamic program over spans (big nested loop)
  (3) Root selection + backpointer reconstruction + printing

You are free to choose your exact data structures, as long as you can:
  - store best scores for labels over spans
  - remember how each best item was built (backpointers)
  - reconstruct a bracketed tree string at the end

-----------------------------------------------------------------------------
0) GRAMMAR + PROBABILITIES + <unk>
-----------------------------------------------------------------------------
* When reading a sequence of POS tags, map each tag to itself if in vocab, 
  or else to a special token like "<unk>" (but keep original for printing).
* After reconstruction, print the original word as the leaf instead.
* Use log probabilities to avoid underflow:
  score = log P(A -> B C) + score(left) + score(right)

-----------------------------------------------------------------------------
1) READ ONE SENTENCE LINE → TOKENS → POS TAGS → DIAGONAL INIT
-----------------------------------------------------------------------------
- Read lines from train.pos as (word, tag) tuples using read_pos_files().
- Run your BiLSTM POS tagger on the words to get one POS per token.
  * Hint: to confirm that CKY works, first just use the true POS tags rather than running it through your tagger.

- Create two core tables for CKY (choose your own structures, examples below):
    chart:   stores best scores for labels over spans
             indexable by span (i, k) and then by label
    backptr: stores how that best label@span was formed
             (for terminals: the terminal tag; for binary: (left_label, split_index, right_label))

  Example shapes (you can pick others):
    chart[(i, k)][label]  -> best_score (log-prob or prob)
    backptr[(i, k)][label] -> for terminal: stored tag
                              for binary: (left_label, j, right_label)

- Diagonal initialization (length-1 spans [i, i+1)):
    For each position i:
      * Use the POS tag(s) for token i as candidate preterminals.
      * Record best scores per POS at (i, i+1).
      * Record backptr so reconstruction can print "(POS word)".

-----------------------------------------------------------------------------
2) CKY DYNAMIC PROGRAM (THE BIG NESTED LOOP)
-----------------------------------------------------------------------------
The standard CKY fill uses three nested loops over span length, start index,
and split point. Conceptually:

  for span_length in 2..n:
    for i in 0..(n - span_length):
      k = i + span_length
      initialize chart[(i, k)] and backptr[(i, k)] (empty)

      for j in (i+1)..(k-1):   # split index
        # Consider all ways to combine a left piece (i, j) with a right piece (j, k)
        for each left_label in chart[(i, j)]:
          for each right_label in chart[(j, k)]:
            # Check if any rule A -> left_label right_label exists in your PCFG
            for each A with P(A -> left_label right_label):
              candidate_score = chart[(i, j)][left_label] + \
                                chart[(j, k)][right_label] + \
                                log P(A -> left_label right_label)
              if candidate_score is better than current chart[(i, k)][A]:
                  update chart[(i, k)][A] = candidate_score
                  set backptr[(i, k)][A] = (left_label, j, right_label)

Notes:
  - Only binary rules are considered here (CNF).
  - Keep everything in log-space abd use addition rather than multiplication.

-----------------------------------------------------------------------------
3) ROOT SELECTION, RECONSTRUCTION, PRINTING
-----------------------------------------------------------------------------
- After the table is filled, focus on the full span (0, n).
  * Prefer the designated start symbol (e.g., 'TOP') if present at (0, n).
  * If 'TOP' is not present, produce an empty parse.

- Reconstruct the tree via backpointers:
  * Define a recursive function:
      reconstruct(label, i, k):
        bp = backptr[(i, k)][label]
        if bp is a terminal word (or "<unk>"):
            return "(label word_or_original)"
        else:
            (left_label, j, right_label) = bp
            left_subtree  = reconstruct(left_label,  i, j)
            right_subtree = reconstruct(right_label, j, k)
            return f"(label {left_subtree} {right_subtree})"

  * Ensure terminals print the original word here rather than POS tags.

- Output:
  * Print the bracketed tree string for each input sentence (or an empty line
    if no parse), one sentence per line.
  * Print the final score for TOP at (0, n) as a log-prob.

-----------------------------------------------------------------------------
4) PRACTICAL TIPS / DECISIONS (YOU CHOOSE)
-----------------------------------------------------------------------------
- Data structures:
    * dict-of-dicts is fine; you can also use defaultdicts.
    * You can index chart/backptr by tuples (i, k) or use a 2D list.

- Efficiency:
    * Iterate only over labels that actually occur in the subspans.
    * If your PCFG is stored by RHS (B, C) -> {A: prob}, you can quickly find
      candidate parents A for a given pair (B, C).

- Scores:
    * Prefer log-space: add logs instead of multiplying probabilities.

- Debugging:
    * Print the diagonal cells after initialization to verify POS entries.
    * For a tiny sentence (2–3 words), print intermediate chart cells per length.
    * If reconstruction fails, check that backptr entries are actually written
      whenever you write a score.

-----------------------------------------------------------------------------
5) MINIMUM I/O LOOP
-----------------------------------------------------------------------------
for each line from stdin:
  tokens = line.split()
  tags = run_pos_tagger(orig_tokens)

  initialize empty chart/backptr

  # diagonal init
  for i in range(n):
    fill chart[(i, i+1)] and backptr[(i, i+1)] with POS entries

  # CKY nested loops (length, start i, split j) using binary PCFG rules
  fill chart/backptr for spans of length >= 2

  if TOP in chart[(0, n)]:
      tree_str = reconstruct('TOP', 0, n)   # bracketed
      print(tree_str)
      print(logprob_of_TOP_to_stderr)
  else:
      print("")  # empty line if no parse
"""
import math
import torch
import sys
import collections
import nltk
from utils import read_pos_file
from mmashigonlp.part1 import BiLSTMTagger
from mmashigonlp.part2 import build_grammar
"""You should not need any other imports, but you may import anything that helps."""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
counts, probs, cfg = build_grammar("data/train.trees")

def apply_unary_closure(chart, backptr, cfg, i, k):
    """Apply unary closure to handle unary rules (A -> B)."""
    changed = True
    while changed:
        changed = False
        current_items = list(chart[(i, k)].items())
        for B, scoreB in current_items:
            rhs = (B,)
            if rhs not in cfg:
                continue
            for A, p in cfg[rhs].items():
                cand = scoreB + math.log(p)
                if cand > chart[(i, k)].get(A, -math.inf):
                    chart[(i, k)][A] = cand
                    backptr[(i, k)][A] = (B, None, None)  # unary
                    changed = True

def reconstruct(label, i, k, backptr):
    """Reconstruct the parse tree from backpointers."""
    bp = backptr[(i, k)][label]
    
    # Terminal case
    if bp[0] == "TERMINAL":
        return f"({label} {bp[1]})"
    
    # Unary rule case
    if bp[1] is None:
        return f"({label} {reconstruct(bp[0], i, k, backptr)})"
    
    # Binary rule case
    B, j, C = bp
    left = reconstruct(B, i, j, backptr)
    right = reconstruct(C, j, k, backptr)
    return f"({label} {left} {right})"

def cky_parse(words, pos_tags, cfg, probs):
    """
    CKY parsing algorithm.
    
    Args:
        words: List of word strings
        pos_tags: List of POS tag strings
        cfg: Grammar rules indexed by RHS
        probs: Probability dictionary
    
    Returns:
        Bracketed parse tree string, or empty string if no parse found
    """
    n = len(words)
    chart = {}
    backptr = {}

    # Diagonal initialization (terminals)
    for i in range(n):
        chart[(i, i+1)] = {}
        backptr[(i, i+1)] = {}
        tag = pos_tags[i]
        
        # Look for preterminal rules: A -> tag_t
        rhs = (tag + "_t",)
        if rhs in cfg:
            for A, p in cfg[rhs].items():
                chart[(i, i+1)][A] = math.log(p)
                backptr[(i, i+1)][A] = ("TERMINAL", words[i])
        
        # Apply unary closure after diagonal initialization
        apply_unary_closure(chart, backptr, cfg, i, i+1)

    # Fill chart for spans of length >= 2
    for span_len in range(2, n+1):
        for i in range(n - span_len + 1):
            k = i + span_len
            chart[(i, k)] = {}
            backptr[(i, k)] = {}
            
            # Try all split points
            for j in range(i+1, k):
                # Try all combinations of left and right labels
                for B in chart[(i, j)]:
                    for C in chart[(j, k)]:
                        rhs = (B, C)
                        
                        # Check if this RHS appears in grammar
                        if rhs in cfg:
                            # Try all possible parent labels A
                            for A, p in cfg[rhs].items():
                                cand = chart[(i, j)][B] + chart[(j, k)][C] + math.log(p)
                                
                                # Update if better score found
                                if cand > chart[(i, k)].get(A, -math.inf):
                                    chart[(i, k)][A] = cand
                                    backptr[(i, k)][A] = (B, j, C)
            
            # Apply unary closure after filling binary rules
            apply_unary_closure(chart, backptr, cfg, i, k)

    # Check if we have a complete parse with TOP
    if (0, n) in chart and "TOP" in chart[(0, n)]:
        return reconstruct("TOP", 0, n, backptr)
    
    return ""

if __name__ == "__main__":
    # Load data
    print("Loading data...")
    train = read_pos_file("data/train.pos")
    val = read_pos_file("data/val.pos")
    test = read_pos_file("data/test.pos")

    # Train BiLSTM tagger
    print("\nTraining BiLSTM POS tagger...")
    model = BiLSTMTagger(train, embedding_dim=128, hidden_dim=256).to(device)
    model.fit(train, lr=0.001, epochs=3)

    # (1) CKY with GOLD POS tags
    print("\n" + "="*80)
    print("=== CKY with GOLD POS on first 10 test sentences ===")
    print("="*80)
    for sent in test[:10]:
        words = [w for w, t in sent]
        gold_tags = [t for w, t in sent]
        tree_str = cky_parse(words, gold_tags, cfg, probs)
        print(tree_str)

    # (2) CKY with PREDICTED POS tags from BiLSTM
    print("\n" + "="*80)
    print("=== CKY with PREDICTED POS (BiLSTM) on first 10 test sentences ===")
    print("="*80)
    
    model.eval()  # Set model to evaluation mode
    
    for sent in test[:10]:
        words = [w for w, t in sent]
        
        # Convert words to indices (matching training preprocessing)
        word_indices = [model.words.numberize(word.lower()) for word in words]
        word_tensor = torch.tensor(word_indices, dtype=torch.long).to(device)
        
        # Get predictions from BiLSTM
        with torch.no_grad():
            scores = model.forward(word_tensor)
            pred_indices = model.predict(scores)
        
        # Convert predicted indices back to POS tag strings
        predicted_tags = [model.tags.denumberize(idx.item()) for idx in pred_indices]
        
        # Parse with predicted tags
        tree_str = cky_parse(words, predicted_tags, cfg, probs)
        print(tree_str)