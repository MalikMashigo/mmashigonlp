import torch
import torch.nn as nn
import torch.optim as optim
import time
import random
import pickle
import nltk
from nltk.corpus import treebank
from utils import Vocab, read_pos_file
"""You should not need any other imports."""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

nltk.download('treebank')
brown = list(treebank.tagged_sents())

class BiLSTMTagger(nn.Module):
	def __init__(self, data, embedding_dim, hidden_dim):
		super().__init__()
		self.words = None
		self.tags = None
		"""TODO: Populate self.words and self.tags as two vocabulary objects using the Vocab class in utils.py.
		This will allow you to easily numberize and denumberize the word vocabulary as well as the tagset.
		Make sure to add <UNK> self.words."""
		
		# Build vocabulary from training data
		all_words = []
		all_tags = []
		for sent in data:
			for word, tag in sent:
				all_words.append(word.lower())
				all_tags.append(tag)
		
		# Create vocabulary objects with Vocab class
		self.words = Vocab()
		self.words.add('<UNK>')  # Add unknown token first
		for word in all_words:
			self.words.add(word)
		
		self.tags = Vocab()
		self.tags.add('<UNK>')  # Add for compatibility with numberize method
		for tag in all_tags:
			self.tags.add(tag)
		
		self.embedding_dim = embedding_dim
		self.hidden_dim = hidden_dim
		"""	TODO: Initialize layers."""
		# embedding
		self.embedding = nn.Embedding(len(self.words), embedding_dim)
		# lstm
		self.lstm = nn.LSTM(embedding_dim, hidden_dim, bidirectional=True, batch_first=False)
		# dropout
		self.dropout = nn.Dropout(0.5)
		# W_out - multiply by 2 for bidirectional
		self.output_layer = nn.Linear(hidden_dim * 2, len(self.tags))

	def forward(self, sentence):
		"""	TODO: Pass the sentence through the layers of the model. 
			* Because we are using the built-in LSTM, we can pass in an entire sentence rather than iterating through the tokens.
			* IMPORTANT: Because we are dealing with a full sentence now, we have to do minor reshaping. 
				* Before passing the embeddings into the LSTM, we have to do `embeddings.view(len(sentence), 1, -1)`
				* Before passing the LSTM output into dropout, we have to do `lstm_out.view(len(sentence), -1)`
			* Return the output scores from the model (pre-softmax). This will be of shape: len(sentence) x total number of tags, meaning each row corresponds to a word, and the values in each row are the scores for all possible POS tags for that word."""
		
		# Pass through embedding layer
		word_embeddings = self.embedding(sentence)
		
		# Reshape for LSTM: (seq_len, batch_size=1, embedding_dim)
		word_embeddings = word_embeddings.view(len(sentence), 1, -1)
		
		# Pass through bidirectional LSTM
		lstm_output, _ = self.lstm(word_embeddings)
		
		# Reshape LSTM output: (seq_len, hidden_dim*2)
		lstm_output = lstm_output.view(len(sentence), -1)
		
		# Apply dropout
		dropout_output = self.dropout(lstm_output)
		
		# Pass through output layer to get tag scores
		tag_scores = self.output_layer(dropout_output)
		
		return tag_scores

	def predict(self, scores):
		"""	TODO: Return the most likely tag sequence.
			* When the dim argument is provided, torch.argmax(input, dim) returns a tensor containing the indices of the maximum values along that specified dimension.
			* Since each row of scores corresponds to a different word, and each column corresponds to a different tag, specificy dim=1 (take max along columns)."""
		return torch.argmax(scores, dim=1)

	def fit(self, data, lr=0.01, epochs=5):
		"""	TODO: This function is very similar to fit() from HW1."""
		
		# 1. Initialize the optimizer. Use `torch.optim.Adam` with `self.parameters()` and `lr`.
		optimizer = optim.Adam(self.parameters(), lr=lr)
		
		# 2. Set a loss function variable to `nn.CrossEntropyLoss()`. It includes softmax.
		loss_function = nn.CrossEntropyLoss()
		
		# 3. Loop through the specified number of epochs.
		for epoch in range(epochs):
			epoch_start_time = time.time()
			
			#	 1. Put the model into training mode using `self.train()`.
			self.train()
			
			#	 2. Shuffle the training data using random.shuffle().
			random.shuffle(data)
			
			#	 3. Initialize variables to keep track of the total loss (`total_loss`) and the total number of tokens (`total_tokens`).
			total_loss = 0.0
			total_tokens = 0
			
			#	 4. Loop over each sentence in the training data.
			for sentence in data:
				#	 	1. Produce a numberized sequence of the words in the sentence. Make words lowercase first, and convert the sequence to a tensor using something like: `torch.tensor(idxs, dtype=torch.long)`.
				words = [word.lower() for word, tag in sentence]
				tags = [tag for word, tag in sentence]
				
				word_indices = [self.words.numberize(word) for word in words]
				sequence_tensor = torch.tensor(word_indices, dtype=torch.long)
				
				#		2. Prepare the target labels using something like: `targets = torch.tensor([self.tags.numberize(t) for t in tags], dtype=torch.long)`
				targets = torch.tensor([self.tags.numberize(tag) for tag in tags], dtype=torch.long)
				
				#	 	3. Call `self.zero_grad()` to clear any accumulated gradients from the previous update.
				self.zero_grad()
				
				#	 	4. Pass the prepared sequence into the model by doing `self(sentence)` to obtain scores. This automatically calls forward().
				tag_scores = self(sequence_tensor)
				
				#		5. Calculate loss, passing in the output scores and the true target labels.
				loss = loss_function(tag_scores, targets)
				
				#	 	6. Call `loss.backward()` to compute gradients.
				loss.backward()
				
				#		7. Apply gradient clipping to prevent exploding gradients. Use `torch.nn.utils.clip_grad_norm_()` with `self.parameters()` and a `max_norm` of 5.0.
				torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
				
				#		8. Call `optimizer.step()` to update the model parameters using the computed gradients.
				optimizer.step()
				
				#		9. Add `loss.item() * len(targets)` to `total_loss`.
				total_loss += loss.item() * len(targets)
				
				#		10. Add `len(targets)` to `total_tokens`.
				total_tokens += len(targets)
			
			#	5. Compute the average loss per token by dividing `total_loss / total_tokens`.
			average_loss = total_loss / total_tokens
			
			#	6. For debugging, it will be helpful to print the average loss per token and the runtime after each epoch. Average loss per token should always decrease epoch to epoch.
			epoch_time = time.time() - epoch_start_time
			print(f"Epoch {epoch+1}/{epochs} - Average Loss: {average_loss:.4f} - Time: {epoch_time:.2f}s")

	def evaluate(self, data):
		"""	TODO: Iterating over the sentences in the data, calculate POS tagging accuracy. 
			* Use `self.eval()` and `with torch.no_grad()` so that the model is not trained during evaluation.
			* Prepare the sequence and target labels as in fit().
			* Use self.predict() to get the predicted tags, and then check if it matches the real next character found in the data.
			* Divide the total correct predictions by the total number of tokens to get the final accuracy."""
		
		self.eval()
		
		num_correct = 0
		total_tokens = 0
		
		with torch.no_grad():
			for sentence in data:
				# Prepare word sequence and true tags
				words = [word.lower() for word, tag in sentence]
				tags = [tag for word, tag in sentence]
				
				word_indices = [self.words.numberize(word) for word in words]
				sequence_tensor = torch.tensor(word_indices, dtype=torch.long)
				targets = torch.tensor([self.tags.numberize(tag) for tag in tags], dtype=torch.long)
				
				# Get model predictions
				tag_scores = self(sequence_tensor)
				predicted_tags = self.predict(tag_scores)
				
				# Count correct predictions
				num_correct += (predicted_tags == targets).sum().item()
				total_tokens += len(targets)
		
		accuracy = num_correct / total_tokens
		return accuracy

if __name__ == '__main__':
	"""TODO: (reference HW1 part3.py)
	* Use read_pos_file() from utils.py to read train.pos, val.pos, and test.pos.
	* Initialize the model with training data, embedding dim 128, and hidden dim 256.
	* Train the model, calling fit(), on the training data.
	* Test the model, calling evaluate(), on the validation and test data.
	* Predict outputs for the first ten examples in test.pos.
	* Remove all instances of `raise NotImplementedError`!
	"""
	
	# Read POS data files
	train_sentences = read_pos_file('data/train.pos')
	val_sentences = read_pos_file('data/val.pos')
	test_sentences = read_pos_file('data/test.pos')
	
	# Initialize the BiLSTM model
	print("Initializing BiLSTM POS Tagger...")
	model = BiLSTMTagger(train_sentences, embedding_dim=128, hidden_dim=256)
	print(f"Vocabulary size: {len(model.words)}")
	print(f"Tagset size: {len(model.tags)}")
	
	# Train the model
	print("\nTraining model...")
	model.fit(train_sentences, lr=0.01, epochs=5)
	
	# Evaluate on validation set
	print("\nEvaluating on validation set...")
	val_accuracy = model.evaluate(val_sentences)
	print(f"Validation Accuracy: {val_accuracy*100:.2f}%")
	
	# Evaluate on test set
	print("\nEvaluating on test set...")
	test_accuracy = model.evaluate(test_sentences)
	print(f"Test Accuracy: {test_accuracy*100:.2f}%")
	
	# Save the model
	print("\nSaving model...")
	with open('bilstm_tagger.pkl', 'wb') as f:
		pickle.dump(model, f)
	
	# Predict on first 10 test sentences
	print("\n" + "="*80)
	print("Predictions for first 10 test sentences:")
	print("="*80)
	
	model.eval()
	for i, sentence in enumerate(test_sentences[:10]):
		words = [word for word, tag in sentence]
		true_tags = [tag for word, tag in sentence]
		
		# Prepare sequence
		word_indices = [model.words.numberize(word.lower()) for word in words]
		sequence_tensor = torch.tensor(word_indices, dtype=torch.long)
		
		# Get predictions
		with torch.no_grad():
			tag_scores = model(sequence_tensor)
			predicted_indices = model.predict(tag_scores)
		
		predicted_tags = [model.tags.denumberize(idx.item()) for idx in predicted_indices]
		
		# Display results
		print(f"\n--- Sentence {i+1} ---")
		print(f"Words:      {' '.join(words)}")
		print(f"True tags:  {' '.join(true_tags)}")
		print(f"Predicted:  {' '.join(predicted_tags)}")
		
		# Highlight mismatches
		mismatches = []
		for j, (true_tag, pred_tag) in enumerate(zip(true_tags, predicted_tags)):
			if true_tag != pred_tag:
				mismatches.append(f"{words[j]}({true_tag}->{pred_tag})")
		
		if mismatches:
			print(f"Errors:     {', '.join(mismatches)}")
		else:
			print(f"Errors:     None - Perfect!")