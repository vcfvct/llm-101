# Chapter 01: Bigram Language Model

## What Is A Language Model?

A language model predicts the next token from previous tokens. Given a sequence:

```text
w1, w2, ..., w(n-1)
```

the model estimates:

```text
P(w_n | w_1, w_2, ..., w_(n-1))
```

In practice, this probability distribution lets a model score text, generate text, autocomplete sentences, support speech recognition, improve machine translation, and power chatbots.

## Probability Basics

Language modeling is based on conditional probability.

```text
P(A | B) = P(A and B) / P(B)
```

For a sentence, the full probability can be decomposed with the chain rule:

```text
P(w1, w2, ..., wn)
= P(w1) * P(w2 | w1) * P(w3 | w1, w2) * ... * P(wn | w1, ..., w(n-1))
```

This exact form is difficult to estimate because there are too many possible histories. The key simplification is the Markov assumption: the next token depends only on a limited recent context.

## Bigram Model

A Bigram model uses a first-order Markov assumption:

```text
P(w_n | w_1, ..., w_(n-1)) ~= P(w_n | w_(n-1))
```

So each token depends only on the token immediately before it.

The sentence probability becomes:

```text
P(w1, w2, ..., wn)
= P(w1) * P(w2 | w1) * P(w3 | w2) * ... * P(wn | w(n-1))
```

Usually we add special sentence markers:

```text
<s>  sentence start
</s> sentence end
```

Then the first word can be modeled as:

```text
P(w1 | <s>)
```

## Training A Bigram Model

Training is just counting token pairs in a corpus.

Main steps:

1. Preprocess text into tokens.
2. Add `<s>` and `</s>` to each sentence.
3. Build a vocabulary.
4. Count each bigram pair `(previous_token, current_token)`.
5. Count how often each previous token appears.
6. Convert counts into probabilities.

Maximum likelihood estimation:

```text
P(w_i | w_(i-1)) = count(w_(i-1), w_i) / count(w_(i-1))
```

Example:

```text
If "the dog" appears 3 times
and "the" appears before any token 10 times,
then P(dog | the) = 3 / 10 = 0.3
```

## Smoothing

A problem with raw counts is that unseen bigrams get probability `0`. If one bigram in a sentence has probability `0`, the whole sentence probability becomes `0`.

Laplace smoothing fixes this by adding one fake count to every possible next token:

```text
P(w_i | w_(i-1)) = (count(w_(i-1), w_i) + 1) / (count(w_(i-1)) + V)
```

where `V` is the vocabulary size.

Other smoothing approaches include add-k smoothing, Good-Turing smoothing, interpolation, and backoff.

## Text Generation

Once trained, generation is simple:

1. Start with `<s>`.
2. Look up possible next tokens and their probabilities.
3. Randomly sample the next token using those probabilities.
4. Repeat until `</s>` or a max length is reached.

Pseudo-flow:

```text
current = <s>
while current != </s>:
    next = sample_from(P(next | current))
    append next
    current = next
```

Because sampling is probabilistic, the same model can generate different outputs each time.

## Why Bigram Is Useful

Bigram models are simple, interpretable, and useful for learning the core idea of language modeling:

```text
learn probabilities from data, then use them to predict or generate text
```

They are also a good stepping stone toward neural language models and modern LLMs.

## Limitations

Bigram models have major weaknesses:

1. Very short context: they only look at one previous token.
2. Poor long-range coherence: generated text may sound locally correct but globally meaningless.
3. Data sparsity: many valid token pairs never appear in the training data.
4. No semantic understanding: the model only counts surface-level token transitions.
5. Weak generalization: it cannot understand that similar words may behave similarly unless those exact pairs appear in training data.

To overcome these limits, later models use longer context windows, word embeddings, neural networks, RNNs, and Transformers.

## Key Takeaways

- A language model estimates the probability of the next token.
- A Bigram model predicts each token using only the previous token.
- Training a Bigram model mainly means counting token pairs.
- Smoothing prevents unseen bigrams from receiving zero probability.
- Bigram models are limited but provide a clear foundation for understanding modern LLMs.
