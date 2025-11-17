
# Tokenization Setup for Building an LLM From Scratch

This contains two tokenizer-related files :

---

## `tokenizer_from_scratch.ipynb`

This notebook is for **learning and understanding** how tokenization works at a low level.

### **What it contains**

* A complete **Byte Pair Encoding (BPE)** tokenizer built **from scratch**
* **Pure Python** implementation

### **Steps included**

* Preparing the vocabulary
* Counting token pair frequencies
* Merging most frequent pairs
* Learning BPE merge rules
* Applying BPE to tokenize new words

---

## `tokenizer.py`

This code is for **actual training of your LLM**.

Instead of manually building a tokenizer, it uses **tiktoken**, the tokenizer family used by GPT models.

### **Why we use tiktoken**

* Already trained on **massive datasets**
* Produces tokens compatible with modern LLM architectures
* Contain special tokens like endoftext ,begginigoftext for better understanding to the llm

