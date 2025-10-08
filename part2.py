import trees
import fileinput
import collections
import re
"""You should not need any other imports, but you may import anything that helps."""

counts = collections.defaultdict(collections.Counter)
probs = {}
cfg = {}
"""TODO: Collect all the tree branching rules used in the parses in train.trees, and count their frequencies.
	* Use trees.Tree.from_str(), bottomup(), and other helpful functions from trees.py.
	* Goal: end up with three dictionaries, counts, probs, and cfg. 
		* counts has entries count[LHS][RHS], like count[NP][(DT, NN)].
		* probs has entries prob[LHS][RHS] = count[LHS][RHS] / sum(count[LHS].values())
		* cfg simply has the rules of the grammar, stored using whichever structure is usable to you for your CKY implementation. For instance, indexing by RHS may be easier to look up for CKY (cfg[RHS][LHS].
		* To include terminal words as POS_t (e.g., NN_t) as you're constructing the CFG: 
			if len(node.children) == 1: # terminal rules
				rhs = (node.label.split('_')[-1]+'_t',) # rhs = (NN_t,)
"""

def build_grammar(path):
	trees_data = []
	with open(path, "r") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			trees_data.append(trees.Tree.from_str(line))

	# count rules
	counts = collections.defaultdict(collections.Counter)
	for tree in trees_data:
		for node in tree.bottomup():
			if len(node.children) == 0:
				continue
			lhs = node.label
			if len(node.children) == 1 and len(node.children[0].children) == 0:
				base_pos = lhs.split('_')[-1]
				rhs = (base_pos + "_t",)
			else:
				rhs = tuple(child.label for child in node.children)
			counts[lhs][rhs] += 1

	# compute probabilities
	probs = collections.defaultdict(dict)
	for lhs in counts:
		total = sum(counts[lhs].values())
		for rhs in counts[lhs]:
			probs[lhs][rhs] = counts[lhs][rhs] / total

	# build cfg dictionary (index by RHS for CKY convenience)
	cfg = collections.defaultdict(collections.Counter)
	for lhs in counts:
		for rhs in counts[lhs]:
			cfg[rhs][lhs] = probs[lhs][rhs]

	return counts, probs, cfg

if __name__ == "__main__":
	# read all trees from stdin (train.trees)
	trees_data = []
	for line in fileinput.input():
		line = line.strip()
		if not line:
			continue
		trees_data.append(trees.Tree.from_str(line))

	# count rules
	for tree in trees_data:
		for node in tree.bottomup():
			if len(node.children) == 0:
				continue
			lhs = node.label
			if len(node.children) == 1 and len(node.children[0].children) == 0:
				base_pos = lhs.split('_')[-1]
				rhs = (base_pos + "_t",)
			else:
				rhs = tuple(child.label for child in node.children)
			counts[lhs][rhs] += 1

	# compute probabilities
	probs = collections.defaultdict(dict)
	for lhs in counts:
		total = sum(counts[lhs].values())
		for rhs in counts[lhs]:
			probs[lhs][rhs] = counts[lhs][rhs] / total

	# build cfg dictionary
	cfg = collections.defaultdict(collections.Counter)
	for lhs in counts:
		for rhs in counts[lhs]:
			cfg[rhs][lhs] = probs[lhs][rhs]

	# print PCFG in readable format
	for lhs in probs:
		for rhs, prob in probs[lhs].items():
			rhs_str = " ".join(rhs)
			print(f"{lhs} -> {rhs_str} # {prob:.4f}")

	# report statistics
	unique_rules = sum(len(counts[lhs]) for lhs in counts)
	print(f"\nNumber of unique rules: {unique_rules}")

	all_rules = []
	for lhs in counts:
		for rhs in counts[lhs]:
			all_rules.append(((lhs, rhs), counts[lhs][rhs]))
	all_rules.sort(key=lambda x: x[1], reverse=True)
	print("\nTop five most frequent rules:")
	for (lhs, rhs), c in all_rules[:5]:
		print(f"{lhs} -> {' '.join(rhs)} : {c}")

	np_rules = list(probs["NP"].items())
	np_rules.sort(key=lambda x: x[1], reverse=True)
	print("\nTop five highest-probability NP rules:")
	for rhs, p in np_rules[:5]:
		print(f"NP -> {' '.join(rhs)} : {p:.4f}")