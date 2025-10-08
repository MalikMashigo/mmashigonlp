# NLP HW1

Please find the homework assignment instructions [here](https://docs.google.com/document/d/1K8s_Ecms0cIqRO1PKPFs2bfFVFfZpc1nFoEhtxRlCaM/edit?tab=t.5c3153xm9mha).

## Part 1
* Model accuracy:
Validation Accuracy: 95.64%
Test Accuracy: 95.69%
* Free response:
1. The BiLSTM POS tagger demonstrates strong overall performance with 95.69% test accuracy, and this is clearly reflected in the first 10 sentences where 5 out of 10 sentences (sentences 3, 6, 8, 9, and 10) are tagged perfectly with no errors. The model excels at several aspects of POS tagging: it handles simple, unambiguous cases exceptionally well, such as the single-word interjection "thanks" in sentence 8, and it reliably tags common function words like pronouns (PRP), determiners (DT), prepositions (IN/TO), and punctuation (PUNC) which never produce errors across these examples.

However, the model does struggle with specific categories of words. It makes 5 errors across 5 different sentences, with particular difficulty in distinguishing between verb forms (VB vs VBP in "arrive"), proper nouns versus common nouns (NN vs NNP in "airport" and "airlines"), and WH-word subcategories (WDT vs WP in "what").

2. The incorrect tagging patterns reveal several underlying causes related to both linguistic ambiguity and training data characteristics. In sentence 1, "arrive" is tagged as VBP (present tense verb) instead of VB (base form verb), which likely occurs because the word "arrive" appears after the modal "should" where base form is required, but the model may have encountered "arrive" more frequently in present tense contexts during training, especially since the word form is identical for both uses.

3. The errors in these examples are predominantly micro-level mistakes, meaning the model gets the broad grammatical category correct but errs on fine-grained distinctions within that category, which is significantly less severe than macro-level errors. Examining each error: VB→VBP is a micro-level error where both tags represent verbs and the model only confuses the specific verb form (base versus present tense), NN→NNP is a micro-level error within the noun category distinguishing common from proper nouns, WDT→WP is a micro-level error within WH-words (both are interrogative words in the same broad category), and NNP→NNS is a micro-level error staying within the noun domain but confusing proper versus plural common.

## Part 2
* How many unique rules are there?
419

* What are the top five most frequent rules, and how many times did each occur?
IN -> IN_t : 482
PUNC -> PUNC_t : 469
NP_NNP -> NNP_t : 451
NNP -> NNP_t : 408
NN -> NN_t : 281

* What are the top five highest-probability rules with left-hand side NNP, and what are their probabilities?
NP -> NNP NNP : 0.1928
NP -> NP NP* : 0.1159
NP -> DT NN : 0.1014
NP -> DT NNS : 0.0855
NP -> DT NP* : 0.0841

* Free Response: Did the most frequent rules surprise you? Why or why not?
Not really, honestly. Most of the top rules make a lot of sense when you think about it. The terminal rules (like NN -> NN_t) being super frequent is pretty obvious, literally every single word in the training data creates one of these rules, so of course they're gonna dominate the counts. Same deal with punctuation rules for periods and commas - every sentence has to end with something. The phrasal structure rules weren't surprising either. Like, NP -> DT NN (stuff like "the dog" or "a house") is probably one of the most basic patterns in English, so seeing it show up a ton makes sense. That's just how we build noun phrases.

## Part 3
* CKY parses using gold POS tags:
(TOP (S (NP (DT the) (NN flight)) (VP (MD should) (VP (VB arrive) (VP* (PP (IN at) (NP (CD eleven) (RB a.m))) (NP_NN tomorrow))))) (PUNC .))
(TOP (S (NP_PRP i) (VP (MD would) (VP (VB like) (S_VP (TO to) (VP (VB find) (NP (NP (DT a) (NN flight)) (SBAR (WHNP_WDT that) (S_VP (VBZ goes) (VP* (PP (IN from) (NP (NNP la) (NP* (NNP guardia) (NN airport)))) (PP (TO to) (NP (NNP san) (NNP jose)))))))))))) (PUNC .))
(TOP (S_VP (VB show) (VP* (NP_PRP me) (NP (NP (DT the) (NNS flights)) (NP* (PP (IN from) (NP_NNP newark)) (PP (TO to) (NP (NNP los) (NNP angeles))))))) (PUNC .))

(TOP (S_VP (VB show) (VP* (NP_PRP me) (NP (NP (DT the) (NP* (NNP t) (NNP w))) (NP* (NNP a) (NN flight))))) (PUNC .))
(TOP (S (NP_PRP i) (VP (MD would) (VP (VB like) (S_VP (TO to) (VP (VB travel) (PP (TO to) (NP_NNP westchester))))))) (PUNC .))
(TOP (S_VP (VB list) (NP (NP (NNP american) (NP* (NNP airlines) (NNS flights))) (NP* (PP (IN from) (NP (NNP new) (NP* (NNP york) (NNP newark)))) (PP (TO to) (NP_NNP nashville))))) (PUNC .))
(TOP (INTJ_UH thanks) (PUNC .))
(TOP (SBARQ (WHNP_WHNP (WDT what) (NNS flights)) (SQ (VBP are) (SQ* (NP_NP_EX there) (SQ* (PP (IN from) (NP_NNP nashville)) (PP (TO to) (NP (NP (NNP houston) (NP* (NN tomorrow) (NN evening))) (SBAR (WHNP_WDT that) (S_VP (VBP serve) (NP_NN dinner))))))))) (PUNC ?))
(TOP (S (NP_PRP i) (VP (MD 'd) (VP (VB like) (S_VP (TO to) (VP (VB fly) (NP (JJ next) (NNP friday))))))) (PUNC .))
* CKY parses using predicted POS tags:
(TOP (S (NP (DT the) (NN flight)) (VP (MD should) (VP (VB arrive) (VP* (PP (IN at) (NP (CD eleven) (RB a.m))) (NP_NN tomorrow))))) (PUNC .))
(TOP (S (NP_PRP i) (VP (MD would) (VP (VB like) (S_VP (TO to) (VP (VB find) (NP (NP (DT a) (NN flight)) (SBAR (WHNP_WDT that) (S_VP (VBZ goes) (VP* (PP (IN from) (NP (NNP la) (NP* (NNP guardia) (NNP airport)))) (PP (TO to) (NP (NNP san) (NNP jose)))))))))))) (PUNC .))
(TOP (S_VP (VB show) (VP* (NP_PRP me) (NP (NP (DT the) (NNS flights)) (NP* (PP (IN from) (NP_NNP newark)) (PP (TO to) (NP (NNP los) (NNP angeles))))))) (PUNC .))

(TOP (S_VP (VB show) (VP* (NP_PRP me) (NP (NP (DT the) (NP* (NNP t) (NNP w))) (NP (DT a) (NN flight))))) (PUNC .))
(TOP (S (NP_PRP i) (VP (MD would) (VP (VB like) (S_VP (TO to) (VP (VB travel) (PP (TO to) (NP_NNP westchester))))))) (PUNC .))
(TOP (S_VP (VB list) (NP (NP (NNP american) (NP* (NNP airlines) (NNS flights))) (NP* (PP (IN from) (NP (NNP new) (NP* (NNP york) (NNP newark)))) (PP (TO to) (NP_NNP nashville))))) (PUNC .))
(TOP (INTJ_UH thanks) (PUNC .))

(TOP (S (NP_PRP i) (VP (MD 'd) (VP (VB like) (S_VP (TO to) (VP (VB fly) (NP (JJ next) (NNP friday))))))) (PUNC .))
* Free response:
1. There are no significant difference in parse success. Both gold tags and predicted tags successfully parse all 9 sentences shown.
Both approaches successfully parse all 9 sentences shown in the output, indicating that the BiLSTM tagger achieved high accuracy on this test set. The parses are nearly identical with only one minor difference occurring in sentence 2, where the word "airport" receives different POS tags: the gold standard labels it as a common noun (NN) while the BiLSTM incorrectly predicts it as a proper noun (NNP).
2. The parser likely performs well on several sentences, most notably sentence 7 ("thanks") which is extremely simple with just a single word plus punctuation, making it nearly impossible to parse incorrectly. Additionally, sentences 1, 3, 4, 5, and 9 are strong candidates for accurate parsing because they are relatively short declarative or imperative sentences with common grammatical structures. These sentences feature standard patterns like subject-verb-object constructions and modal verb phrases such as "should arrive" and "would like," along with straightforward prepositional phrases.
3. The parser likely struggles most with sentence 2, which is the longest and most complex sentence in the test set. This sentence contains a nested relative clause, multiple prepositional phrases, and a deeply embedded structure that creates numerous attachment ambiguity points where the parser must decide how different constituents relate to each other. Sentence 8 also presents significant challenges due to its question structure, which requires an SBARQ root and involves inverted word order ("what flights are there"), along with nested clauses containing a relative pronoun ("that serve dinner"). 